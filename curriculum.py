"""Continuous curriculum scheduler for RL Catan training.

Design rationale
----------------
Hard stage transitions (random → heuristic) create abrupt distribution shifts
that destabilise the policy.  Instead we use a single continuous parameter
alpha ∈ [0, 1] that linearly ramps over training:

    alpha = min(1.0, step / ramp_steps)

Each of the 3 opponent slots independently samples:
    heuristic  with probability alpha
    random     with probability 1 - alpha

A per-step cap prevents excessively hard games early in training, giving the
agent time to learn basic strategy before facing strong opponents exclusively.

Tuning guide
------------
ramp_steps = 50_000  (default)
  Increase if the agent stagnates in early training; decrease if it's breezing
  through random opponents too quickly (>90% win rate before alpha reaches 0.5).

cap_schedule default: [(0, 1), (10_000, 2), (30_000, 3)]
  Conservative schedule: [(0, 1), (20_000, 2), (50_000, 3)]
  Aggressive schedule:   [(0, 1), (5_000, 2),  (15_000, 3)]

Future extension
----------------
Add OpponentType.RL_SNAPSHOT to the sampling once frozen checkpoints are ready.
Extend sample_types() with a separate rl_alpha ramp that activates after alpha
reaches 1.0, so the difficulty ladder becomes: random → heuristic → self-play.
"""
from __future__ import annotations

import random
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class OpponentType(Enum):
    RANDOM      = "random"
    HEURISTIC   = "heuristic"
    RL_SNAPSHOT = "rl_snapshot"   # frozen checkpoint — hook for future self-play


@dataclass
class CurriculumConfig:
    """All tunable knobs for the continuous curriculum."""

    # How many training steps to ramp alpha from 0 → 1
    ramp_steps: int = 200_000

    # List of (step_threshold, max_heuristic_per_game).
    # At each step the highest satisfied threshold determines the cap.
    cap_schedule: List[Tuple[int, int]] = field(default_factory=lambda: [
        (0,        1),   # gate handles early suppression; max 1 heuristic once gate opens
        (30_000,   2),   # 30k+: at most 2 heuristics
        (70_000,   3),   # 70k+: up to 3 heuristics
    ])

    # Performance gate: heuristic opponents are suppressed until recent
    # vs_random win rate reaches this threshold.  0.0 disables the gate.
    min_random_winrate_gate: float = 0.70

    # Rolling window size used by the logger
    log_window: int = 200


class CurriculumScheduler:
    """Manages difficulty ramp, opponent sampling, and rolling metrics.

    Thread-safe if only one thread calls make_opponents().
    """

    def __init__(self, config: CurriculumConfig, seed: int = 42) -> None:
        self.cfg    = config
        self._rng   = random.Random(seed)
        self._logger = CurriculumLogger(window=config.log_window)
        self._gate_open: bool = False   # hysteresis state: True once opened

    # ── Core difficulty ───────────────────────────────────────────────────────

    def alpha(self, step: int) -> float:
        """Continuous difficulty in [0, 1]."""
        return min(1.0, step / max(1, self.cfg.ramp_steps))

    def max_heuristic(self, step: int) -> int:
        """Cap on heuristic opponents at this training step."""
        cap = 1
        for threshold, max_h in self.cfg.cap_schedule:
            if step >= threshold:
                cap = max_h
        return cap

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample_types(
        self,
        step: int,
        recent_winrate: float = 0.0,
        rl_alpha: float = 0.0,    # probability that each non-heuristic slot is RL_SNAPSHOT
    ) -> List[OpponentType]:
        """Sample 3 opponent types, respecting alpha, the heuristic cap, the
        performance gate, and optional self-play probability.

        rl_alpha > 0 enables self-play: non-heuristic slots become RL_SNAPSHOT
        with probability rl_alpha (requires a snapshot pool in the caller).
        """
        # One-way performance gate.
        if self.cfg.min_random_winrate_gate > 0.0:
            if not self._gate_open and recent_winrate >= self.cfg.min_random_winrate_gate:
                self._gate_open = True
            if not self._gate_open:
                return [OpponentType.RANDOM] * 3

        a   = self.alpha(step)
        cap = self.max_heuristic(step)
        types: List[OpponentType] = []
        h_count = 0
        for _ in range(3):
            if h_count < cap and self._rng.random() < a:
                types.append(OpponentType.HEURISTIC)
                h_count += 1
            elif rl_alpha > 0.0 and self._rng.random() < rl_alpha:
                types.append(OpponentType.RL_SNAPSHOT)
            else:
                types.append(OpponentType.RANDOM)
        return types

    def make_opponents(
        self,
        step: int,
        game_seed: int,
        rl_policy=None,           # frozen policy snapshot for RL_SNAPSHOT seats
        recent_winrate: float = 0.0,
        rl_alpha: float = 0.0,    # probability of self-play seat (0 = disabled)
    ) -> List:
        """Build 3 opponent agent objects for this game."""
        from random_agent import RandomAgent
        from heuristic_agent import HeuristicAgent

        types = self.sample_types(step, recent_winrate=recent_winrate, rl_alpha=rl_alpha)
        random.Random(game_seed + 17).shuffle(types)   # randomise seat assignment

        opponents = []
        for i, t in enumerate(types, start=1):
            agent_seed = game_seed * 7 + i * 13
            if t == OpponentType.HEURISTIC:
                opponents.append(HeuristicAgent(pid=i, seed=agent_seed))
            elif t == OpponentType.RL_SNAPSHOT and rl_policy is not None:
                from rl_agent import RLAgent   # deferred — only when actually needed
                opponents.append(RLAgent(pid=i, policy=rl_policy, training=False))
            else:   # RANDOM, or RL_SNAPSHOT without a loaded policy
                opponents.append(RandomAgent(pid=i, seed=agent_seed))

        self._logger.record(opponents)
        return opponents

    # ── Metrics ───────────────────────────────────────────────────────────────

    def get_metrics(self, step: int) -> Dict:
        """Return a snapshot of current curriculum state for logging."""
        return {
            "alpha":                 round(self.alpha(step), 4),
            "max_heuristic_cap":     self.max_heuristic(step),
            "rolling_avg_heuristic": round(self._logger.rolling_avg_heuristic(), 3),
            "h_distribution":        self._logger.h_count_distribution(),
        }

    def label(self, step: int) -> str:
        """Short human-readable description for progress lines."""
        a = self.alpha(step)
        avg = self._logger.rolling_avg_heuristic()
        return f"α={a:.2f}  H̄={avg:.2f}"


class CurriculumLogger:
    """Rolling window statistics on opponent difficulty."""

    def __init__(self, window: int = 200) -> None:
        self._h_counts: deque = deque(maxlen=window)

    def record(self, opponents: List) -> None:
        from heuristic_agent import HeuristicAgent
        self._h_counts.append(
            sum(1 for a in opponents if isinstance(a, HeuristicAgent))
        )

    def rolling_avg_heuristic(self) -> float:
        if not self._h_counts:
            return 0.0
        return sum(self._h_counts) / len(self._h_counts)

    def h_count_distribution(self) -> Dict[int, float]:
        if not self._h_counts:
            return {}
        c = Counter(self._h_counts)
        total = len(self._h_counts)
        return {k: round(v / total, 3) for k, v in sorted(c.items())}
