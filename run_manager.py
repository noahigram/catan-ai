"""Manages the directory structure, file paths, and shared index for training runs.

Every call to train() creates a new RunManager, which:
  - Makes  runs/<timestamp>/
            runs/<timestamp>/checkpoints/
            runs/<timestamp>/config.json
            runs/<timestamp>/log.csv        (written by the training loop)
            runs/<timestamp>/best.pt        (overwritten only on improvement)
            runs/<timestamp>/best_random.pt (overwritten only on improvement)
            runs/<timestamp>/latest.pt      (always the most recent weights)
  - Updates runs/index.csv at the end of training.

Checkpoint resolution (for --resume / --checkpoint flags)
  - A direct .pt path  → used as-is
  - A run directory    → resolves to best.pt inside it
"""
from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


# ── Git helpers ───────────────────────────────────────────────────────────────

def _git_info() -> Dict[str, str]:
    def _run(cmd: list) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return {
        "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    }


# ── RunManager ────────────────────────────────────────────────────────────────

class RunManager:
    """One instance per training run. Owns directory structure and index updates."""

    RUNS_ROOT  = Path("runs")
    INDEX_PATH = RUNS_ROOT / "index.csv"
    INDEX_FIELDS = [
        "run_id", "git_commit", "git_branch",
        "num_episodes", "ramp_steps", "eps_ramp_steps", "ppo_epochs", "clip_eps",
        "best_vs_heuristic", "best_vs_random",
    ]

    def __init__(self, config: Dict[str, Any], run_id: Optional[str] = None) -> None:
        """Create the run directory and save config.json.

        Args:
            config: All hyperparameters and metadata for this run.
            run_id: Override the auto-generated timestamp (e.g. 'pre-refactor').
        """
        self.run_id          = run_id or datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.run_dir         = self.RUNS_ROOT / self.run_id
        self.checkpoints_dir = self.run_dir / "checkpoints"

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(exist_ok=True)

        git = _git_info()
        self.full_config: Dict[str, Any] = {
            "run_id":     self.run_id,
            "git_commit": git["commit"],
            "git_branch": git["branch"],
            **config,
        }
        (self.run_dir / "config.json").write_text(
            json.dumps(self.full_config, indent=2, default=str)
        )

        self._best_heuristic: float = 0.0
        self._best_random:    float = 0.0

    # ── Path properties ───────────────────────────────────────────────────────

    @property
    def log_path(self) -> Path:
        return self.run_dir / "log.csv"

    @property
    def best_path(self) -> Path:
        return self.run_dir / "best.pt"

    @property
    def latest_path(self) -> Path:
        return self.run_dir / "latest.pt"

    @property
    def best_random_path(self) -> Path:
        return self.run_dir / "best_random.pt"

    def checkpoint_path(self, episode: int) -> Path:
        return self.checkpoints_dir / f"ep_{episode}.pt"

    # ── Checkpoint saving ─────────────────────────────────────────────────────

    def save_latest(self, policy) -> None:
        """Overwrite latest.pt with the current weights."""
        policy.save(str(self.latest_path))

    def save_checkpoint(self, policy, episode: int) -> None:
        """Write a periodic checkpoint; never overwrites a previous one."""
        policy.save(str(self.checkpoint_path(episode)))

    def save_if_best(self, policy, vs_heuristic: float, vs_random: float) -> None:
        """Update best.pt and/or best_random.pt if either score improves."""
        if vs_heuristic > self._best_heuristic:
            self._best_heuristic = vs_heuristic
            policy.save(str(self.best_path))
            print(f"  *** New best vs heuristic: {vs_heuristic:.2%} → best.pt ***")
        if vs_random > self._best_random:
            self._best_random = vs_random
            policy.save(str(self.best_random_path))
            print(f"  *** New best vs random:    {vs_random:.2%} → best_random.pt ***")

    # ── Index management ──────────────────────────────────────────────────────

    def finalize(self) -> None:
        """Append (or update) this run's row in runs/index.csv. Call at end of training."""
        self.RUNS_ROOT.mkdir(exist_ok=True)
        row = {
            "run_id":            self.run_id,
            "git_commit":        self.full_config.get("git_commit", ""),
            "git_branch":        self.full_config.get("git_branch", ""),
            "num_episodes":      self.full_config.get("num_episodes", ""),
            "ramp_steps":        self.full_config.get("ramp_steps", ""),
            "eps_ramp_steps":    self.full_config.get("eps_ramp_steps", ""),
            "ppo_epochs":        self.full_config.get("ppo_epochs", ""),
            "clip_eps":          self.full_config.get("clip_eps", ""),
            "best_vs_heuristic": f"{self._best_heuristic:.4f}",
            "best_vs_random":    f"{self._best_random:.4f}",
        }
        rows: list = []
        if self.INDEX_PATH.exists():
            with open(self.INDEX_PATH, newline="") as f:
                rows = list(csv.DictReader(f))
        updated = False
        for i, r in enumerate(rows):
            if r.get("run_id") == self.run_id:
                rows[i] = row
                updated = True
                break
        if not updated:
            rows.append(row)
        with open(self.INDEX_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.INDEX_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    # ── Checkpoint resolution ─────────────────────────────────────────────────

    @staticmethod
    def resolve_checkpoint(path: str) -> str:
        """Resolve a checkpoint argument to a concrete .pt file path.

        Accepts:
          - A run directory path → returns best.pt inside it
          - A direct .pt file path → returned as-is
        """
        p = Path(path)
        if p.is_dir():
            candidate = p / "best.pt"
            if candidate.exists():
                return str(candidate)
            raise FileNotFoundError(f"No best.pt found in run directory: {p}")
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    @staticmethod
    def resolve_log(path: str) -> str:
        """Resolve a log argument to a concrete CSV file path.

        Accepts:
          - A run directory path → returns log.csv inside it
          - A direct CSV file path → returned as-is
        """
        p = Path(path)
        if p.is_dir():
            candidate = p / "log.csv"
            if candidate.exists():
                return str(candidate)
            raise FileNotFoundError(f"No log.csv found in run directory: {p}")
        return str(p)
