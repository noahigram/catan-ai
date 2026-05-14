"""Diagnostic: win-rate distribution of 1 HeuristicAgent vs 3 RandomAgents.

Usage:
    python3 diagnose.py             # 10,000 games
    python3 diagnose.py 1000        # custom count
"""
from __future__ import annotations

import random
import sys
import time
from collections import defaultdict
from typing import List

from agents import RandomAgent
from heuristic_agent import HeuristicAgent
from game import CatanGame, Phase


# ── Game runner ───────────────────────────────────────────────────────────────

def run_game(agents: List, seed: int) -> int:
    """Run a full game. Returns winning pid, or -1 if turn limit reached."""
    game = CatanGame(seed=seed)

    while game.phase == Phase.ROLL_FOR_ORDER:
        for pid in list(game._order_pending):
            agents[pid].act(game)

    while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        if game.active_player:
            agents[game.active_player.pid].act(game)

    steps = 0
    while game.phase != Phase.GAME_OVER and steps < 3000:
        steps += 1
        phase = game.phase
        if phase == Phase.ROLL:
            agents[game.active_player.pid].act(game)
        elif phase == Phase.DISCARD:
            for dp in list(game._must_discard.keys()):
                agents[dp].act(game)
        elif phase in (Phase.MOVE_ROBBER, Phase.STEAL):
            agents[game.active_player.pid].act(game)
        elif phase == Phase.ACTION:
            agents[game.active_player.pid].act(game)

    return game.winner.pid if game.winner else -1


# ── Main diagnostic ───────────────────────────────────────────────────────────

def main() -> None:
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    base_seed = 42
    rng = random.Random(base_seed)

    # Counters
    wins_by_seat:          defaultdict = defaultdict(int)   # pid → total wins
    wins_by_type:          dict        = {"heuristic": 0, "random": 0, "timeout": 0}
    h_games_in_seat:       defaultdict = defaultdict(int)   # which seat heuristic occupied
    h_wins_in_seat:        defaultdict = defaultdict(int)   # wins while in that seat
    total_turns:           list        = []

    print(f"Running {n_games:,} games — 1 HeuristicAgent vs 3 RandomAgents")
    print(f"Heuristic seat is randomised each game.\n")

    t0 = time.time()
    for i in range(n_games):
        game_seed = rng.randint(0, 999_999)
        h_seat    = rng.randint(0, 3)           # random seat for heuristic each game

        agents = []
        for pid in range(4):
            s = game_seed * 7 + pid * 13
            agents.append(
                HeuristicAgent(pid=pid, seed=s) if pid == h_seat
                else RandomAgent(pid=pid, seed=s)
            )

        winner_pid = run_game(agents, game_seed)

        h_games_in_seat[h_seat] += 1
        if winner_pid < 0:
            wins_by_type["timeout"] += 1
        elif winner_pid == h_seat:
            wins_by_type["heuristic"] += 1
            wins_by_seat[winner_pid]  += 1
            h_wins_in_seat[h_seat]    += 1
        else:
            wins_by_type["random"]   += 1
            wins_by_seat[winner_pid] += 1

        # Progress every 500 games
        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate    = (i + 1) / elapsed
            eta     = (n_games - i - 1) / rate
            h_rate  = wins_by_type["heuristic"] / (i + 1)
            print(
                f"  {i+1:6,}/{n_games:,}  "
                f"heuristic: {h_rate:.1%}  "
                f"{rate:.1f} games/s  ETA {eta/60:.1f}m",
                flush=True,
            )

    elapsed = time.time() - t0

    # ── Report ────────────────────────────────────────────────────────────────

    bar = "═" * 64
    print(f"\n{bar}")
    print(f"  DIAGNOSTIC RESULTS  ({n_games:,} games in {elapsed:.1f}s)")
    print(bar)

    # ── Win rate by type ──────────────────────────────────────────────────────
    h  = wins_by_type["heuristic"]
    r  = wins_by_type["random"]
    to = wins_by_type["timeout"]
    decided = h + r

    print(f"\n── Win rate by player type ({'decided games only' if to else 'all games'}) ──")
    print(f"  Heuristic (1 agent):  {h:6,} wins  {h/n_games:6.1%} of all  "
          f"{h/decided:6.1%} of decided")
    print(f"  Random    (3 agents): {r:6,} wins  {r/n_games:6.1%} of all  "
          f"{r/decided:6.1%} of decided")
    print(f"  Per random agent:     {'—':>6}       {'—':>6}         "
          f"{r/decided/3:6.1%} per agent")
    if to:
        print(f"  Timeout (3000 turns): {to:6,} games  {to/n_games:.1%}")

    # ── Win rate by seat ──────────────────────────────────────────────────────
    print(f"\n── Wins by seat (turn order: 0→1→2→3→0…) ──────────────")
    print(f"  {'Seat':>4}  {'Wins':>7}  {'Win%':>7}  │  H in seat  H wins  H win%")
    print(f"  {'────':>4}  {'─────':>7}  {'─────':>7}  │  {'─────────':>9}  {'──────':>6}  {'──────':>6}")
    for seat in range(4):
        seat_wins = wins_by_seat[seat]
        h_in      = h_games_in_seat[seat]
        h_w       = h_wins_in_seat[seat]
        h_pct     = h_w / h_in if h_in else 0.0
        print(f"  {seat:>4}  {seat_wins:>7,}  {seat_wins/n_games:>7.1%}  │  "
              f"{h_in:>9,}  {h_w:>6,}  {h_pct:>6.1%}")

    # ── Heuristic seat distribution ───────────────────────────────────────────
    print(f"\n── Heuristic seat distribution (expected ~25% each) ────")
    for seat in range(4):
        count = h_games_in_seat[seat]
        bar_w = int(count / n_games * 200)
        print(f"  Seat {seat}: {'█' * bar_w}{'░' * (50 - bar_w)}  "
              f"{count:6,} ({count/n_games:.1%})")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n── Summary ──────────────────────────────────────────────")
    print(f"  Heuristic win rate:       {h/decided:.1%}")
    print(f"  Random win rate per seat: {r/decided/3:.1%}")
    print(f"  Heuristic edge:           {h/decided - 1/4:+.1%} over random baseline (25%)")
    seat_win_rates = {s: wins_by_seat[s] / n_games for s in range(4)}
    best_seat = max(seat_win_rates, key=seat_win_rates.get)
    worst_seat = min(seat_win_rates, key=seat_win_rates.get)
    print(f"  Best seat:  {best_seat} ({seat_win_rates[best_seat]:.1%})  "
          f"Worst seat: {worst_seat} ({seat_win_rates[worst_seat]:.1%})")
    spread = seat_win_rates[best_seat] - seat_win_rates[worst_seat]
    print(f"  Seat spread: {spread:.1%}  "
          f"({'significant first-mover advantage' if spread > 0.05 else 'no significant seat bias'})")
    print()


if __name__ == "__main__":
    main()
