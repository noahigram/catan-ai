"""Behavioural cloning pretraining for GNNCatanPolicy.

Collects (state, action_type, param_idx) tuples by observing HeuristicAgent
games, then trains GNNCatanPolicy via cross-entropy on the type head and the
relevant spatial parameter head.

Usage
-----
# Collect data and train:
.venv/bin/python3 pretrain.py --games 5000 --epochs 20

# Save pretrained GNN for RL fine-tuning:
.venv/bin/python3 pretrain.py --games 5000 --epochs 20 --out checkpoints/pretrained.pt

# Resume RL from the pretrained weights:
.venv/bin/python3 train.py --resume checkpoints/pretrained.pt --games 50000 --eps-ramp-steps 0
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
from random_agent import RandomAgent
from heuristic_agent import HeuristicAgent
from policy import (
    GNNCatanPolicy, get_topology,
    ACTION_TYPES, WANT_RESOURCES,
    extract_features, extract_graph_features,
)


# ── Recording wrapper ─────────────────────────────────────────────────────────

class RecordingGame(CatanGame):
    """CatanGame subclass that intercepts ACTION-phase calls for pid=0,
    recording (features_before_action, action_type_idx, param_idx) tuples
    for behavioural-cloning training.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.bc_pid:       int         = 0
        self.bc_recording: bool        = False
        self.bc_data:      List[Tuple] = []   # (x, type_idx, param_idx, param_key)

    def _bc_snap(self) -> torch.Tensor:
        return extract_features(self, self.bc_pid)

    def _bc_log(self, x: torch.Tensor, action: str,
                 param_idx: Optional[int], param_key: Optional[str]) -> None:
        if action not in ACTION_TYPES:
            return
        self.bc_data.append((x, ACTION_TYPES.index(action), param_idx, param_key))

    def build_settlement(self, pid: int, vid: int):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().build_settlement(pid, vid)
            if result.ok:
                self._bc_log(x, "build_settlement", vid, "vertex")
            return result
        return super().build_settlement(pid, vid)

    def upgrade_to_city(self, pid: int, vid: int):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().upgrade_to_city(pid, vid)
            if result.ok:
                self._bc_log(x, "upgrade_city", vid, "vertex")
            return result
        return super().upgrade_to_city(pid, vid)

    def build_road(self, pid: int, eid: int):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().build_road(pid, eid)
            if result.ok:
                self._bc_log(x, "build_road", eid, "edge")
            return result
        return super().build_road(pid, eid)

    def maritime_trade(self, pid: int, give_res: Resource,
                       ratio: int, want_res: Resource):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().maritime_trade(pid, give_res, ratio, want_res)
            if result.ok:
                action   = f"trade_{give_res.name.lower()}"
                want_idx = WANT_RESOURCES.index(want_res) if want_res in WANT_RESOURCES else None
                self._bc_log(x, action, want_idx, "want")
            return result
        return super().maritime_trade(pid, give_res, ratio, want_res)

    def buy_dev_card(self, pid: int):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().buy_dev_card(pid)
            if result.ok:
                self._bc_log(x, "buy_dev_card", None, None)
            return result
        return super().buy_dev_card(pid)

    def play_dev_card(self, pid: int, card: DevCard):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().play_dev_card(pid, card)
            if result.ok and card == DevCard.KNIGHT:
                self._bc_log(x, "play_knight", None, None)
            return result
        return super().play_dev_card(pid, card)

    def end_turn(self, pid: int):
        if self.bc_recording and pid == self.bc_pid:
            x = self._bc_snap()
            result = super().end_turn(pid)
            if result.ok:
                self._bc_log(x, "end_turn", None, None)
            return result
        return super().end_turn(pid)


# ── Data collection ───────────────────────────────────────────────────────────

def _print_action_dist(dataset: List[Tuple]) -> None:
    counts: Dict[str, int] = {}
    for _, type_idx, _, _ in dataset:
        name = ACTION_TYPES[type_idx]
        counts[name] = counts.get(name, 0) + 1
    total = len(dataset)
    print("  Action distribution:")
    for name in ACTION_TYPES:
        c = counts.get(name, 0)
        print(f"    {name:20s}: {c:6d}  ({100*c/max(total,1):.1f}%)")


def collect_gnn_data(
    n_games: int  = 5_000,
    seed:    int  = 0,
    verbose: bool = True,
) -> List[Dict]:
    """Run n_games with HeuristicAgent at seat 0 and record all ACTION-phase
    decisions as per-sample dicts containing global + graph features.

    Each sample dict:
        global_feats : (39,)    — scalar player/game state
        tile_feats   : (19, 8)  — per-tile features
        vertex_feats : (54, 16) — per-vertex features (dynamic + port)
        action_type  : int      — index into ACTION_TYPES
        param_idx    : int|None
        param_key    : str|None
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

        while game.phase == Phase.ROLL_FOR_ORDER:
            for pid in list(game._order_pending):
                agents[pid].act(game)

        while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            if game.active_player:
                agents[game.active_player.pid].act(game)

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
                    g_feats = extract_features(game, 0)
                    tf, vf  = extract_graph_features(game, 0)
                    pre_count = len(game.bc_data)
                    game.bc_recording = True
                    agents[0].act(game)
                    game.bc_recording = False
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


# ── GNN behavioural cloning training ─────────────────────────────────────────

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
        print(f"\n  Training BC: {n} samples | {n_epochs} epochs | "
              f"lr={lr} | batch={batch_size}")

    for epoch in range(1, n_epochs + 1):
        perm       = list(range(n))
        random.shuffle(perm)
        total_loss = total_type = total_param = 0.0
        n_batches  = 0

        for start in range(0, n, batch_size):
            batch = [dataset[perm[j]] for j in range(start, min(start + batch_size, n))]

            type_loss_terms:  List[torch.Tensor] = []
            param_loss_terms: List[torch.Tensor] = []

            for sample in batch:
                g  = sample['global_feats']
                tf = sample['tile_feats']
                vf = sample['vertex_feats']
                ti = sample['action_type']
                pi = sample['param_idx']

                type_logits, _, h, v_emb, tile_f = policy.forward_type(g, tf, vf, topo)
                type_loss_terms.append(
                    F.cross_entropy(type_logits.unsqueeze(0), torch.tensor([ti]))
                )

                if pi is not None:
                    param_logits = policy.forward_param(h, v_emb, tile_f, ti, topo)
                    if param_logits is not None:
                        param_loss_terms.append(
                            F.cross_entropy(param_logits.unsqueeze(0), torch.tensor([pi]))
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
            print(f"  epoch {epoch:3d}/{n_epochs}"
                  f"  loss={total_loss/n_batches:.4f}"
                  f"  type={total_type/n_batches:.4f}"
                  f"  param={total_param/n_batches:.4f}")

    return policy


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Behavioural cloning pretraining for GNNCatanPolicy"
    )
    p.add_argument("--games",      type=int,   default=5_000,
                   help="Heuristic games to collect data from (default 5000)")
    p.add_argument("--epochs",     type=int,   default=20,
                   help="BC training epochs (default 20)")
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--batch-size", type=int,   default=64)
    p.add_argument("--seed",       type=int,   default=0)
    p.add_argument("--out",        default="checkpoints/pretrained.pt",
                   help="Output path for pretrained weights")
    args = p.parse_args()

    os.makedirs("checkpoints", exist_ok=True)

    print(f"Collecting data from {args.games:,} heuristic games...")
    t0      = time.time()
    dataset = collect_gnn_data(n_games=args.games, seed=args.seed)
    print(f"Collection done in {(time.time()-t0)/60:.1f} min\n")

    gnn_policy = GNNCatanPolicy(hidden=128)
    print(f"GNN parameters: {sum(p.numel() for p in gnn_policy.parameters()):,}")
    train_gnn_bc(gnn_policy, dataset, n_epochs=args.epochs,
                 lr=args.lr, batch_size=args.batch_size)

    gnn_policy.save(args.out)
    print(f"\nPretrained weights saved → {args.out}")
    print(f"Resume RL fine-tuning with:")
    print(f"  python3 train.py --resume {args.out} --games 50000 --eps-ramp-steps 0")


if __name__ == "__main__":
    main()
