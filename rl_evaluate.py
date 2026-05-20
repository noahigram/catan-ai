"""Tournament evaluation: RL vs Random vs LLM, win-rate curve, hypothesis answer."""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from typing import List, Optional, Tuple

from game import CatanGame, Phase, run_game as _run_game
from policy import GNNCatanPolicy, FEATURE_DIM
from rl_agent import RLAgent
from run_manager import RunManager


# ── Single-game runner (generic seats) ───────────────────────────────────────

def run_game_with_agents(agents: list, seed: int, max_steps: int = 3000) -> int:
    """Run a full game. Returns winning pid (or highest-VP pid on turn limit)."""
    game = CatanGame(seed=seed)
    winner = _run_game(game, agents, max_steps=max_steps)
    if winner != -1:
        return winner
    return max(range(4), key=lambda i: game.players[i].victory_points(game.board))


# ── Match runners ──────────────────────────────────────────────────────────────

def rl_vs_random(policy: CatanPolicy, n_games: int = 100, seed_start: int = 0) -> float:
    from random_agent import RandomAgent
    wins = 0
    for i in range(n_games):
        rl = RLAgent(pid=0, policy=policy, training=False)
        opponents = [RandomAgent(pid=j, seed=(seed_start + i) * 7 + j) for j in range(1, 4)]
        winner = run_game_with_agents([rl, *opponents], seed=seed_start + i)
        if winner == 0:
            wins += 1
        print(f"\r  RL vs Random  {i+1}/{n_games}  wins={wins}", end="", flush=True)
    print()
    return wins / n_games


def llm_vs_random(llm_model: str, n_games: int = 50, seed_start: int = 10_000) -> float:
    from random_agent import RandomAgent
    from llm_agent import OllamaAgent
    wins = 0
    for i in range(n_games):
        llm = OllamaAgent(pid=0, model=llm_model)
        opponents = [RandomAgent(pid=j, seed=(seed_start + i) * 7 + j) for j in range(1, 4)]
        winner = run_game_with_agents([llm, *opponents], seed=seed_start + i)
        if winner == 0:
            wins += 1
        print(f"\r  LLM vs Random  {i+1}/{n_games}  wins={wins}", end="", flush=True)
    print()
    return wins / n_games


def rl_vs_llm(policy: CatanPolicy, llm_model: str, n_games: int = 50,
              seed_start: int = 20_000) -> float:
    from llm_agent import OllamaAgent
    wins = 0
    for i in range(n_games):
        rl = RLAgent(pid=0, policy=policy, training=False)
        opponents = [OllamaAgent(pid=j, model=llm_model) for j in range(1, 4)]
        winner = run_game_with_agents([rl, *opponents], seed=seed_start + i)
        if winner == 0:
            wins += 1
        print(f"\r  RL vs LLM  {i+1}/{n_games}  wins={wins}", end="", flush=True)
    print()
    return wins / n_games


# ── Training-curve analysis ────────────────────────────────────────────────────

def load_log(log_csv: str) -> List[dict]:
    with open(log_csv) as f:
        return list(csv.DictReader(f))


def plot_training_curve(rows: List[dict], target: float = 0.5) -> None:
    """Print an ASCII win-rate curve (vs random and vs LLM if available)."""
    episodes = [int(r["episode"]) for r in rows]
    rand_rates = [float(r["vs_random_winrate"]) for r in rows]
    llm_rates = []
    for r in rows:
        raw = r.get("vs_llm_winrate", "")
        llm_rates.append(float(raw) if raw else None)

    has_llm = any(v is not None for v in llm_rates)
    width = 60
    n = len(episodes)

    print(f"\n{'─'*width}")
    print(f"  Win-rate curve  ({n} eval points)")
    print(f"  ● = vs Random   {'○ = vs LLM' if has_llm else '(no LLM data)'}")
    print(f"{'─'*width}")

    for i, ep in enumerate(episodes):
        rr = rand_rates[i]
        bar_r = "●" * int(rr * 40)
        lr_str = ""
        if has_llm and llm_rates[i] is not None:
            lv = llm_rates[i]
            bar_l = "○" * int(lv * 40)
            lr_str = f"  LLM {lv:.1%}"
        print(f"  {ep:5d} | {bar_r:<40} {rr:.1%}{lr_str}")

    print(f"{'─'*width}")

    # Find crossover vs random
    crossover_rand = next(
        (episodes[i] for i, r in enumerate(rand_rates) if r >= target), None
    )
    print(f"  vs Random first ≥{target:.0%} at episode: "
          f"{crossover_rand if crossover_rand else 'not reached'}")

    if has_llm:
        crossover_llm = next(
            (episodes[i] for i, v in enumerate(llm_rates)
             if v is not None and v >= target), None
        )
        print(f"  vs LLM    first ≥{target:.0%} at episode: "
              f"{crossover_llm if crossover_llm else 'not reached'}")
        if crossover_llm:
            print(f"\n  ★ Hypothesis answer: RL needs ~{crossover_llm} training games "
                  f"to achieve a >{target:.0%} win rate vs the LLM.")

    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate RL agent in tournament")
    p.add_argument("--checkpoint", required=True,
                   help="Path to a .pt file or a run directory (loads best.pt).")
    p.add_argument("--vs-llm", metavar="MODEL", default=None,
                   help="Ollama model for RL-vs-LLM match")
    p.add_argument("--games", type=int, default=100,
                   help="Games per matchup")
    p.add_argument("--log", default=None,
                   help="Training log CSV or run directory (for curve plot). "
                        "Defaults to log.csv inside the checkpoint's run directory.")
    p.add_argument("--curve-only", action="store_true",
                   help="Only plot the training curve from --log; skip live eval")
    args = p.parse_args()

    # Resolve checkpoint and log paths
    checkpoint = RunManager.resolve_checkpoint(args.checkpoint)

    # Auto-detect log from run directory when --log is not given
    if args.log:
        log = RunManager.resolve_log(args.log)
    else:
        from pathlib import Path
        candidate = Path(args.checkpoint) / "log.csv"
        log = str(candidate) if candidate.exists() else None

    if args.curve_only:
        if not log or not os.path.exists(log):
            print(f"Log not found. Pass --log <run_dir_or_csv>"); sys.exit(1)
        plot_training_curve(load_log(log))
        return

    policy = GNNCatanPolicy.load(checkpoint, hidden=128)
    print(f"Loaded: {checkpoint}\n")

    print(f"Running {args.games} games: RL vs Random…")
    wr_rand = rl_vs_random(policy, n_games=args.games)
    print(f"  RL vs Random   win rate: {wr_rand:.2%}")

    wr_llm = None
    if args.vs_llm:
        print(f"\nRunning {args.games} games: RL vs LLM ({args.vs_llm})…")
        wr_llm = rl_vs_llm(policy, args.vs_llm, n_games=args.games)
        print(f"  RL vs LLM      win rate: {wr_llm:.2%}")

        print(f"\nRunning {min(args.games, 30)} games: LLM vs Random (baseline)…")
        wr_llm_rand = llm_vs_random(args.vs_llm, n_games=min(args.games, 30))
        print(f"  LLM vs Random  win rate: {wr_llm_rand:.2%}")

    print(f"\n{'═'*50}")
    print(f"  RL vs Random:  {wr_rand:.2%}")
    if wr_llm is not None:
        print(f"  RL vs LLM:     {wr_llm:.2%}")
        if wr_llm > 0.5:
            print(f"  ✓ RL beats LLM (>{wr_llm:.2%})")
        else:
            print(f"  ✗ RL does not yet beat LLM ({wr_llm:.2%})")
    print(f"{'═'*50}")

    if log and os.path.exists(log):
        plot_training_curve(load_log(log))


if __name__ == "__main__":
    main()
