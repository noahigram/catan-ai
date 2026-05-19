"""Behavioural cloning pretraining for CatanPolicy.

Collects (state, action_type, param_idx) tuples by observing HeuristicAgent
games, then trains the policy via cross-entropy on both the type head and the
relevant parameter head. Saves to a separate checkpoint so RL fine-tuning can
start from a strong prior without overwriting any existing weights.

Usage
-----
# Collect data and pretrain from scratch:
.venv/bin/python3 rl_pretrain.py --games 5000 --epochs 20 --out checkpoints/rl_bc_pretrained.pt

# Resume RL from the pretrained weights:
.venv/bin/python3 rl_train.py --resume checkpoints/rl_bc_pretrained.pt --games 50000 --eps-ramp-steps 0

Revert
------
If BC pretraining doesn't help, resume from the original checkpoint instead:
.venv/bin/python3 rl_train.py --resume checkpoints/rl_best_random.pt ...
"""
from __future__ import annotations

import argparse
import math
import random
import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from board import Resource
from game import CatanGame, Phase, DevCard
from agents import RandomAgent
from heuristic_agent import HeuristicAgent
from rl_policy import (
    CatanPolicy, FEATURE_DIM, N_ACTIONS, ACTION_TYPES,
    PARAM_TYPE, WANT_RESOURCES, extract_features,
)


# ── Recording wrapper ────────────────────────────────────────────────────────

class RecordingGame(CatanGame):
    """CatanGame subclass that intercepts action calls for pid=0 during the
    ACTION phase, recording (features_before_action, action_type_idx, param_idx)
    tuples for behavioural-cloning training.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.bc_pid:       int         = 0
        self.bc_recording: bool        = False
        self.bc_data:      List[Tuple] = []   # (x, type_idx, param_idx, param_key)

    # ── Internal helper ───────────────────────────────────────────────────────

    def _bc_snap(self) -> torch.Tensor:
        """Capture features for the recording pid BEFORE the action."""
        return extract_features(self, self.bc_pid)

    def _bc_log(self, x: torch.Tensor, action: str,
                 param_idx: Optional[int], param_key: Optional[str]) -> None:
        if action not in ACTION_TYPES:
            return
        self.bc_data.append((x, ACTION_TYPES.index(action), param_idx, param_key))

    # ── Intercepted action methods ────────────────────────────────────────────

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

def collect_heuristic_data(
    n_games: int = 5_000,
    seed: int    = 0,
    verbose: bool = True,
) -> List[Tuple]:
    """Run n_games with HeuristicAgent at seat 0 and record all ACTION-phase
    decisions as (features, action_type_idx, param_idx, param_key) tuples.
    """
    dataset: List[Tuple] = []
    rng = random.Random(seed)
    t0  = time.time()

    for i in range(n_games):
        gs = rng.randint(0, 99_999)
        game = RecordingGame(seed=gs)
        h    = HeuristicAgent(pid=0, seed=gs)
        opps = [RandomAgent(pid=j, seed=gs + j) for j in range(1, 4)]
        agents = [h, *opps]

        # Roll for order
        while game.phase == Phase.ROLL_FOR_ORDER:
            for pid in list(game._order_pending):
                agents[pid].act(game)

        # Setup (not recorded — setup methods are separate)
        while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            if game.active_player:
                agents[game.active_player.pid].act(game)

        # Main game loop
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
                    game.bc_recording = True
                    agents[pid].act(game)
                    game.bc_recording = False
                else:
                    agents[pid].act(game)

        dataset.extend(game.bc_data)

        if verbose and (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate    = (i + 1) / elapsed
            print(f"  [{i+1:>5}/{n_games}]  samples={len(dataset):>7}"
                  f"  {rate:.1f} g/s  ETA {(n_games-i-1)/rate/60:.0f}m")

    if verbose:
        print(f"\n  Total samples: {len(dataset)}")
        _print_action_dist(dataset)

    return dataset


def _print_action_dist(dataset: List[Tuple]) -> None:
    counts = {}
    for _, type_idx, _, _ in dataset:
        name = ACTION_TYPES[type_idx]
        counts[name] = counts.get(name, 0) + 1
    total = len(dataset)
    print("  Action distribution:")
    for name in ACTION_TYPES:
        c = counts.get(name, 0)
        print(f"    {name:20s}: {c:6d}  ({100*c/max(total,1):.1f}%)")


# ── Behavioural cloning training ─────────────────────────────────────────────

def pretrain_bc(
    policy:     CatanPolicy,
    dataset:    List[Tuple],
    n_epochs:   int   = 20,
    lr:         float = 1e-3,
    batch_size: int   = 128,
    verbose:    bool  = True,
) -> CatanPolicy:
    """Train policy with cross-entropy on type head + active parameter head.

    Loss per sample:
        L = CE(type_logits, action_type_idx)
            + CE(param_logits, param_idx)   [only when param exists]

    The parameter head loss uses forward_param() conditioned on the TRUE action
    type (not the sampled one), exactly as it would be used at inference time.
    """
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    # Build tensors
    xs          = torch.stack([d[0] for d in dataset])
    type_idxs   = torch.tensor([d[1] for d in dataset], dtype=torch.long)
    param_idxs  = [d[2] for d in dataset]   # int or None
    param_keys  = [d[3] for d in dataset]   # str or None

    n = len(dataset)
    if verbose:
        print(f"\n  Training BC: {n} samples | {n_epochs} epochs | lr={lr} | batch={batch_size}")

    for epoch in range(1, n_epochs + 1):
        # Shuffle
        perm = torch.randperm(n)
        xs        = xs[perm]
        type_idxs = type_idxs[perm]
        param_idxs = [param_idxs[i] for i in perm.tolist()]
        param_keys = [param_keys[i] for i in perm.tolist()]

        total_loss  = 0.0
        total_type  = 0.0
        total_param = 0.0
        n_batches   = 0

        for start in range(0, n, batch_size):
            end  = min(start + batch_size, n)
            x_b  = xs[start:end]
            t_b  = type_idxs[start:end]
            pk_b = param_keys[start:end]
            pi_b = param_idxs[start:end]

            # Phase 1: type head loss (whole batch)
            type_logits, _, h = policy.forward_type(x_b)
            type_loss = F.cross_entropy(type_logits, t_b)

            # Phase 2: parameter head loss (per unique param_key in batch)
            param_loss = torch.tensor(0.0)
            n_param    = 0
            for key in ("vertex", "edge", "want"):
                # Gather indices in this batch that use this key
                mask = [
                    j for j, (pk, pi) in enumerate(zip(pk_b, pi_b))
                    if pk == key and pi is not None
                ]
                if not mask:
                    continue

                idx_t   = torch.tensor(mask, dtype=torch.long)
                x_sub   = x_b[idx_t]
                t_sub   = t_b[idx_t]
                pi_sub  = torch.tensor(
                    [pi_b[j] for j in mask], dtype=torch.long
                )

                # Re-run backbone for this sub-batch conditioned on the TRUE type
                # (each sample may have a different action type)
                _, _, h_sub = policy.forward_type(x_sub)
                sub_losses = []
                for si in range(len(mask)):
                    type_idx_si = t_sub[si].item()
                    pl = policy.forward_param(h_sub[si], type_idx_si)
                    if pl is not None:
                        sub_losses.append(
                            F.cross_entropy(pl.unsqueeze(0),
                                            pi_sub[si].unsqueeze(0))
                        )
                if sub_losses:
                    param_loss = param_loss + torch.stack(sub_losses).mean()
                    n_param   += 1

            loss = type_loss + (param_loss / max(n_param, 1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss  += loss.item()
            total_type  += type_loss.item()
            total_param += (param_loss / max(n_param, 1)).item()
            n_batches   += 1

        if verbose:
            print(f"  epoch {epoch:3d}/{n_epochs}"
                  f"  loss={total_loss/n_batches:.4f}"
                  f"  type={total_type/n_batches:.4f}"
                  f"  param={total_param/n_batches:.4f}")

    return policy


# ── Quick evaluation ─────────────────────────────────────────────────────────

def quick_eval(policy: CatanPolicy, n_games: int = 100, seed: int = 900_000) -> float:
    """Evaluate policy vs 3 random agents. Returns win rate."""
    from rl_train import run_one_game
    wins = 0
    rng  = random.Random(seed)
    for i in range(n_games):
        s    = rng.randint(0, 99_999)
        opps = [RandomAgent(pid=j, seed=s + j) for j in range(1, 4)]
        won, _, _, _ = run_one_game(policy, seed=s, opponents=opps, training=False)
        wins += won
    return wins / n_games


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Behavioural cloning pretraining for CatanPolicy")
    p.add_argument("--games",      type=int,   default=5_000,
                   help="Heuristic games to collect data from (default 5000)")
    p.add_argument("--epochs",     type=int,   default=20,
                   help="BC training epochs over the collected dataset (default 20)")
    p.add_argument("--lr",         type=float, default=1e-3,
                   help="Learning rate for BC training (default 1e-3)")
    p.add_argument("--batch-size", type=int,   default=128,
                   help="Mini-batch size (default 128)")
    p.add_argument("--seed",       type=int,   default=0)
    p.add_argument("--out",        default="checkpoints/rl_bc_pretrained.pt",
                   help="Output path for pretrained weights")
    p.add_argument("--eval-games", type=int,   default=200,
                   help="Quick eval games after pretraining (default 200, 0 to skip)")
    p.add_argument("--resume",     default=None,
                   help="Path to existing .pt file to fine-tune (skips random init)")
    args = p.parse_args()

    import os
    os.makedirs("checkpoints", exist_ok=True)

    # Policy init
    if args.resume:
        policy = CatanPolicy.load(args.resume, input_dim=FEATURE_DIM, hidden=128)
        policy.train()
        print(f"Loaded existing weights from: {args.resume}")
    else:
        policy = CatanPolicy(input_dim=FEATURE_DIM, hidden=128)
        print("Initialised fresh policy")

    # Data collection
    print(f"\nCollecting data from {args.games:,} heuristic games...")
    t0      = time.time()
    dataset = collect_heuristic_data(n_games=args.games, seed=args.seed)
    print(f"Collection done in {(time.time()-t0)/60:.1f} min")

    # BC training
    print()
    pretrain_bc(policy, dataset, n_epochs=args.epochs,
                lr=args.lr, batch_size=args.batch_size)

    # Save
    policy.save(args.out)
    print(f"\nPretrained weights saved → {args.out}")
    print("Revert anytime by resuming from checkpoints/rl_best_random.pt instead.")

    # Quick eval
    if args.eval_games > 0:
        print(f"\nQuick eval vs random ({args.eval_games} games)...")
        wr = quick_eval(policy, n_games=args.eval_games, seed=900_000)
        print(f"Win rate vs random (ε=0, pure BC policy): {wr:.2%}")
        print("Note: BC alone won't win — it needs RL fine-tuning to exploit the learned prior.")


if __name__ == "__main__":
    main()
