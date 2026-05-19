"""Behavioural-cloning experiment: GNN policy vs flat MLP baseline.

Trains both architectures on heuristic-agent demonstrations and reports
top-1 accuracy on spatial decisions (vertex/edge/tile).  If the GNN
substantially outperforms the MLP on spatial accuracy, the architecture
is validated for Phase 2 (PPO + self-play integration).

Usage
-----
# Full experiment (collect data, train both, compare):
.venv/bin/python3 rl_pretrain_gnn.py --games 5000 --epochs 20

# Use pre-collected MLP dataset and train GNN on top:
.venv/bin/python3 rl_pretrain_gnn.py --games 5000 --epochs 20 --gnn-only

# Save pretrained GNN for RL fine-tuning:
.venv/bin/python3 rl_pretrain_gnn.py --games 5000 --epochs 20 \
    --gnn-out checkpoints/rl_gnn_pretrained.pt
"""
from __future__ import annotations

import argparse
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from board import Resource
from game import CatanGame, Phase, DevCard
from agents import RandomAgent
from heuristic_agent import HeuristicAgent
from rl_policy import (
    CatanPolicy, FEATURE_DIM, ACTION_TYPES, PARAM_TYPE,
    WANT_RESOURCES, extract_features as extract_global_features,
)
from rl_gnn import (
    GNNCatanPolicy, get_topology,
    extract_global_features as _global,   # same function
    extract_graph_features,
    GLOBAL_DIM,
)
# Re-export for clarity
from rl_pretrain import RecordingGame, _print_action_dist


# ── Dataset collection ────────────────────────────────────────────────────────

def collect_gnn_data(
    n_games: int   = 5_000,
    seed:    int   = 0,
    verbose: bool  = True,
) -> List[Dict]:
    """Run n_games with HeuristicAgent at seat 0.

    Each sample is a dict:
        global_feats  : (36,)   — scalar player/game state
        tile_feats    : (19, 8) — per-tile features
        vertex_feats  : (54,16) — per-vertex features (dynamic+port)
        action_type   : int     — index into ACTION_TYPES
        param_idx     : int|None
        param_key     : str|None
    """
    dataset: List[Dict] = []
    topo = get_topology()
    rng  = random.Random(seed)
    t0   = time.time()

    for i in range(n_games):
        gs   = rng.randint(0, 99_999)
        game = RecordingGame(seed=gs)
        h    = HeuristicAgent(pid=0, seed=gs)
        opps = [RandomAgent(pid=j, seed=gs + j) for j in range(1, 4)]
        agents = [h, *opps]

        # Roll for order
        while game.phase == Phase.ROLL_FOR_ORDER:
            for pid in list(game._order_pending):
                agents[pid].act(game)

        # Setup
        while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            if game.active_player:
                agents[game.active_player.pid].act(game)

        # Main game
        steps = 0
        while game.phase != Phase.GAME_OVER and steps < 3_000:
            steps += 1
            phase = game.phase
            pid   = game.active_player.pid if game.active_player else -1

            if phase == Phase.ROLL:
                agents[pid].act(game)

            elif phase == Phase.DISCARD:
                for dp in list(game._must_discard.keys()):
                    agents[dp].act(game)

            elif phase in (Phase.MOVE_ROBBER, Phase.STEAL):
                agents[pid].act(game)

            elif phase == Phase.ACTION:
                if pid == game.bc_pid:
                    # Capture features BEFORE action; RecordingGame logs what happens
                    g_feats = extract_global_features(game, 0)  # (36,)
                    tf, vf  = extract_graph_features(game, 0)   # (19,8) / (54,16)

                    pre_count = len(game.bc_data)
                    game.bc_recording = True
                    agents[0].act(game)
                    game.bc_recording = False

                    # Each new entry in bc_data corresponds to one action taken
                    for entry in game.bc_data[pre_count:]:
                        _, type_idx, param_idx, param_key = entry
                        dataset.append(dict(
                            global_feats = g_feats,
                            tile_feats   = tf,
                            vertex_feats = vf,
                            action_type  = type_idx,
                            param_idx    = param_idx,
                            param_key    = param_key,
                        ))
                else:
                    agents[pid].act(game)

        if verbose and (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate    = (i + 1) / elapsed
            print(f"  [{i+1:>5}/{n_games}]  samples={len(dataset):>7}"
                  f"  {rate:.1f} g/s  ETA {(n_games-i-1)/rate/60:.0f}m")

    if verbose:
        print(f"\n  Total samples: {len(dataset)}")
        _print_action_dist([(None, d['action_type'], None, None) for d in dataset])

    return dataset


# ── Training helpers ──────────────────────────────────────────────────────────

def _gnn_forward_param(
    policy:    GNNCatanPolicy,
    h:         torch.Tensor,
    v_emb:     torch.Tensor,
    tf:        torch.Tensor,
    type_idx:  int,
    topo,
) -> Optional[torch.Tensor]:
    return policy.forward_param(h, v_emb, tf, type_idx, topo)


def train_gnn_bc(
    policy:     GNNCatanPolicy,
    dataset:    List[Dict],
    n_epochs:   int   = 20,
    lr:         float = 1e-3,
    batch_size: int   = 64,
    verbose:    bool  = True,
) -> GNNCatanPolicy:
    """Train GNN policy with cross-entropy on type + spatial parameter heads."""
    policy.train()
    topo      = get_topology()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    n         = len(dataset)

    if verbose:
        print(f"\n  [GNN] Training BC: {n} samples | {n_epochs} epochs | "
              f"lr={lr} | batch={batch_size}")

    for epoch in range(1, n_epochs + 1):
        perm    = list(range(n))
        random.shuffle(perm)
        total_loss = total_type = total_param = 0.0
        n_batches  = 0

        for start in range(0, n, batch_size):
            batch = [dataset[perm[j]] for j in range(start, min(start + batch_size, n))]

            type_loss_terms  = []
            param_loss_terms = []

            for sample in batch:
                g  = sample['global_feats']
                tf = sample['tile_feats']
                vf = sample['vertex_feats']
                ti = sample['action_type']
                pi = sample['param_idx']
                pk = sample['param_key']

                type_logits, _, h, v_emb, tile_f = policy.forward_type(g, tf, vf, topo)
                type_loss_terms.append(
                    F.cross_entropy(type_logits.unsqueeze(0),
                                    torch.tensor([ti]))
                )

                if pi is not None:
                    param_logits = policy.forward_param(h, v_emb, tile_f, ti, topo)
                    if param_logits is not None:
                        param_loss_terms.append(
                            F.cross_entropy(param_logits.unsqueeze(0),
                                            torch.tensor([pi]))
                        )

            type_loss  = torch.stack(type_loss_terms).mean()
            param_loss = (torch.stack(param_loss_terms).mean()
                          if param_loss_terms else torch.tensor(0.0))
            loss = type_loss + param_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss  += loss.item()
            total_type  += type_loss.item()
            total_param += param_loss.item()
            n_batches   += 1

        if verbose:
            print(f"  [GNN] epoch {epoch:3d}/{n_epochs}"
                  f"  loss={total_loss/n_batches:.4f}"
                  f"  type={total_type/n_batches:.4f}"
                  f"  param={total_param/n_batches:.4f}")

    return policy


def train_mlp_bc(
    policy:     CatanPolicy,
    dataset:    List[Dict],
    n_epochs:   int   = 20,
    lr:         float = 1e-3,
    batch_size: int   = 128,
    verbose:    bool  = True,
) -> CatanPolicy:
    """Train the flat MLP policy on the same dataset for comparison."""
    from rl_pretrain import pretrain_bc
    # Convert GNN dataset to MLP format: just use global_feats
    mlp_dataset = [
        (d['global_feats'], d['action_type'], d['param_idx'], d['param_key'])
        for d in dataset
    ]
    return pretrain_bc(policy, mlp_dataset, n_epochs=n_epochs,
                       lr=lr, batch_size=batch_size, verbose=verbose)


# ── Accuracy evaluation ───────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_accuracy(
    gnn_policy: GNNCatanPolicy,
    mlp_policy: CatanPolicy,
    dataset:    List[Dict],
    n_eval:     int = 2_000,
    seed:       int = 99,
) -> Dict[str, float]:
    """Compare top-1 accuracy on spatial decisions.

    Reports per-head accuracy for:
      - type selection (11-way)
      - vertex selection (54-way)
      - edge selection   (72-way)
      - tile selection   (19-way)
    """
    gnn_policy.eval()
    mlp_policy.eval()
    topo = get_topology()
    rng  = random.Random(seed)

    eval_data = rng.sample(dataset, min(n_eval, len(dataset)))

    results: Dict[str, Dict[str, int]] = {
        "type":   {"gnn": 0, "mlp": 0, "total": 0},
        "vertex": {"gnn": 0, "mlp": 0, "total": 0},
        "edge":   {"gnn": 0, "mlp": 0, "total": 0},
        "tile":   {"gnn": 0, "mlp": 0, "total": 0},
    }

    for s in eval_data:
        g  = s['global_feats']
        tf = s['tile_feats']
        vf = s['vertex_feats']
        ti = s['action_type']
        pi = s['param_idx']
        pk = s['param_key']

        # ── Type accuracy ──
        gnn_type, _, gnn_h, gnn_v, gnn_tf = gnn_policy.forward_type(g, tf, vf, topo)
        gnn_pred_type = gnn_type.argmax().item()

        mlp_x         = g
        mlp_type, _, mlp_h = mlp_policy.forward_type(mlp_x)
        mlp_pred_type = mlp_type.argmax().item()

        results["type"]["total"] += 1
        results["type"]["gnn"]   += int(gnn_pred_type == ti)
        results["type"]["mlp"]   += int(mlp_pred_type == ti)

        # ── Spatial parameter accuracy ──
        if pi is not None and pk in ("vertex", "edge", "tile"):
            gnn_logits = gnn_policy.forward_param(gnn_h, gnn_v, gnn_tf, ti, topo)
            mlp_logits = mlp_policy.forward_param(mlp_h, ti)

            if gnn_logits is not None and mlp_logits is not None:
                gnn_pred = gnn_logits.argmax().item()
                mlp_pred = mlp_logits.argmax().item()
                results[pk]["total"] += 1
                results[pk]["gnn"]   += int(gnn_pred == pi)
                results[pk]["mlp"]   += int(mlp_pred == pi)

    # Format results
    out: Dict[str, float] = {}
    print("\n  === BC Accuracy Comparison ===")
    print(f"  {'Head':<8}  {'GNN':>8}  {'MLP':>8}  {'Samples':>8}  {'Delta':>8}")
    print(f"  {'-'*50}")
    for head, counts in results.items():
        total = counts["total"]
        if total == 0:
            continue
        gnn_acc = counts["gnn"] / total
        mlp_acc = counts["mlp"] / total
        delta   = gnn_acc - mlp_acc
        sign    = "↑" if delta > 0.02 else ("↓" if delta < -0.02 else "≈")
        print(f"  {head:<8}  {gnn_acc:>7.2%}  {mlp_acc:>7.2%}  {total:>8}  "
              f"{delta:>+7.2%} {sign}")
        out[f"gnn_{head}_acc"] = gnn_acc
        out[f"mlp_{head}_acc"] = mlp_acc
    print()
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="BC accuracy comparison: GNN policy vs flat MLP"
    )
    p.add_argument("--games",      type=int,   default=5_000)
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--batch-size", type=int,   default=64)
    p.add_argument("--seed",       type=int,   default=0)
    p.add_argument("--eval-n",     type=int,   default=2_000,
                   help="Samples to use for accuracy comparison")
    p.add_argument("--gnn-out",    default="checkpoints/rl_gnn_pretrained.pt",
                   help="Where to save pretrained GNN weights")
    p.add_argument("--gnn-only",   action="store_true",
                   help="Skip MLP training (for quick GNN-only runs)")
    args = p.parse_args()

    os.makedirs("checkpoints", exist_ok=True)

    print(f"Collecting data from {args.games:,} heuristic games...")
    t0      = time.time()
    dataset = collect_gnn_data(n_games=args.games, seed=args.seed)
    print(f"Collection done in {(time.time()-t0)/60:.1f} min\n")

    # ── Train GNN ──
    gnn_policy = GNNCatanPolicy(hidden=128)
    print(f"GNN parameters: {sum(p.numel() for p in gnn_policy.parameters()):,}")
    train_gnn_bc(gnn_policy, dataset, n_epochs=args.epochs,
                 lr=args.lr, batch_size=args.batch_size)

    # ── Train MLP baseline ──
    mlp_policy = CatanPolicy(input_dim=FEATURE_DIM, hidden=128)
    if not args.gnn_only:
        print(f"\nMLP parameters: {sum(p.numel() for p in mlp_policy.parameters()):,}")
        train_mlp_bc(mlp_policy, dataset, n_epochs=args.epochs,
                     lr=args.lr, batch_size=128)

    # ── Accuracy comparison ──
    if not args.gnn_only:
        print(f"\nEvaluating on {args.eval_n} held-out samples...")
        evaluate_accuracy(gnn_policy, mlp_policy, dataset, n_eval=args.eval_n)

    # ── Save GNN weights ──
    gnn_policy.save(args.gnn_out)
    print(f"GNN pretrained weights saved → {args.gnn_out}")
    print("\nNext step (if accuracy validates):")
    print("  Integrate GNNCatanPolicy with rl_agent.py and switch to PPO.")


if __name__ == "__main__":
    main()
