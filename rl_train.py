"""Train the RL Catan agent via REINFORCE with baseline."""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from typing import List, Optional, Tuple

import torch
import torch.nn.utils as nn_utils

from agents import RandomAgent
from heuristic_agent import HeuristicAgent
from game import CatanGame, Phase
from rl_policy import CatanPolicy, FEATURE_DIM
from rl_agent import RLAgent
from curriculum import CurriculumConfig, CurriculumScheduler


# ── Opponent pool builder ─────────────────────────────────────────────────────

def make_opponents(
    seed: int,
    n_heuristic: int,
    n_rl: int = 0,
    rl_policy: Optional[CatanPolicy] = None,
    mixed: bool = False,
    mixed_rng: Optional[random.Random] = None,
) -> List:
    """Build the 3 opponent agents (seats 1–3).

    Seat types are shuffled each game so seat position doesn't bias learning.
    mixed=True: each seat is independently 50/50 heuristic vs random (n_heuristic ignored).
    n_rl > 0:   that many seats use a frozen rl_policy (training=False).
    """
    if mixed:
        rng = mixed_rng or random.Random(seed)
        opponents = []
        for i in range(1, 4):
            agent_seed = seed * 7 + i * 13
            if rng.random() < 0.5:
                opponents.append(HeuristicAgent(pid=i, seed=agent_seed))
            else:
                opponents.append(RandomAgent(pid=i, seed=agent_seed))
        return opponents

    n_random = 3 - n_heuristic - n_rl
    assert n_random >= 0, "n_heuristic + n_rl must be ≤ 3"

    # Build a shuffled type list so RL doesn't learn to exploit fixed seat positions
    types = ["rl"] * n_rl + ["heuristic"] * n_heuristic + ["random"] * n_random
    random.Random(seed + 17).shuffle(types)

    opponents = []
    for i, agent_type in enumerate(types, start=1):
        agent_seed = seed * 7 + i * 13
        if agent_type == "rl" and rl_policy is not None:
            opponents.append(RLAgent(pid=i, policy=rl_policy, training=False))
        elif agent_type == "heuristic":
            opponents.append(HeuristicAgent(pid=i, seed=agent_seed))
        else:
            opponents.append(RandomAgent(pid=i, seed=agent_seed))
    return opponents


def opponent_label(opponents: List) -> str:
    """Short label like '1RL+2H' describing the opponent mix."""
    n_rl = sum(1 for a in opponents if isinstance(a, RLAgent))
    n_h  = sum(1 for a in opponents if isinstance(a, HeuristicAgent))
    n_r  = sum(1 for a in opponents if isinstance(a, RandomAgent))
    parts = []
    if n_rl: parts.append(f"{n_rl}RL")
    if n_h:  parts.append(f"{n_h}H")
    if n_r:  parts.append(f"{n_r}R")
    return "+".join(parts)


# ── Game runner for training ──────────────────────────────────────────────────

def run_one_game(
    policy: CatanPolicy,
    seed: int,
    opponents: List,
    training: bool = True,
    gamma: float = 0.99,
) -> Tuple[bool, RLAgent]:
    """Play one full game: RL (seat 0) vs the provided opponent agents.
    Returns (rl_won, rl_agent_with_episode_buffer)."""
    game = CatanGame(seed=seed)
    rl = RLAgent(pid=0, policy=policy, training=training, gamma=gamma)
    agents = [rl, *opponents]

    def all_act(pid_list):
        for pid in pid_list:
            agents[pid].act(game)

    # Roll for order
    while game.phase == Phase.ROLL_FOR_ORDER:
        for pid in list(game._order_pending):
            agents[pid].act(game)

    # Setup
    while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        if game.active_player:
            agents[game.active_player.pid].act(game)

    # Main loop
    MAX_STEPS = 3000
    steps = 0
    while game.phase != Phase.GAME_OVER and steps < MAX_STEPS:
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
            pid = game.active_player.pid
            agents[pid].act(game)
            # VP shaping for RL agent
            if pid == 0 and training:
                rl.record_step_reward(game)

    won = game.winner is not None and game.winner.pid == 0
    return won, rl, game



# ── REINFORCE update ──────────────────────────────────────────────────────────

def compute_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    t = torch.tensor(returns, dtype=torch.float32)
    # Normalize for stability (skip if only 1 step)
    if len(t) > 1:
        t = (t - t.mean()) / (t.std() + 1e-8)
    return t


def reinforce_update(
    optimizer: torch.optim.Optimizer,
    log_probs: List[torch.Tensor],
    values: List[torch.Tensor],
    rewards: List[float],
    gamma: float,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
) -> float:
    """One REINFORCE-with-baseline gradient step. Returns scalar loss."""
    if not log_probs:
        return 0.0

    returns = compute_returns(rewards, gamma)
    lp = torch.stack(log_probs)
    v  = torch.stack(values)

    advantages = (returns - v.detach())
    actor_loss  = -(lp * advantages).mean()
    critic_loss = ((returns - v) ** 2).mean()
    # Entropy bonus to encourage exploration
    entropy = -lp.exp().clamp(1e-9).log().mul(lp.exp()).mean()
    loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy

    optimizer.zero_grad()
    loss.backward()
    nn_utils.clip_grad_norm_(
        [p for p in optimizer.param_groups[0]["params"]], max_norm=0.5
    )
    optimizer.step()
    return loss.item()


# ── Evaluation ────────────────────────────────────────────────────────────────

def _eval_suite(policy: CatanPolicy, opponents_fn, n_games: int, seed_base: int) -> dict:
    """Run n_games eval games and return win_rate, avg_vp, top2_rate."""
    wins = total_vp = top2s = 0
    for i in range(n_games):
        seed = seed_base + i
        _, _, game = run_one_game(policy, seed, opponents_fn(seed), training=False)
        rl_vp   = game.players[0].victory_points(game.board)
        opp_vps = [game.players[p].victory_points(game.board) for p in range(1, 4)]
        won     = game.winner is not None and game.winner.pid == 0
        top2    = sum(1 for v in opp_vps if v > rl_vp) <= 1
        wins     += won
        total_vp += rl_vp
        top2s    += top2
    return {
        "win_rate":  wins    / n_games,
        "avg_vp":    total_vp / n_games,
        "top2_rate": top2s   / n_games,
    }


def evaluate_vs_heuristic(policy: CatanPolicy, n_games: int = 500, seed_offset: int = 0) -> dict:
    """Primary benchmark: 3 HeuristicAgents. Returns win_rate, avg_vp, top2_rate."""
    dummy_rng = random.Random(0)
    return _eval_suite(
        policy,
        opponents_fn=lambda s: make_opponents(s, n_heuristic=3, mixed=False, mixed_rng=dummy_rng),
        n_games=n_games,
        seed_base=100_000 + seed_offset,
    )


def evaluate_vs_random(policy: CatanPolicy, n_games: int = 50, seed_offset: int = 0) -> dict:
    """Diagnostic benchmark: 3 RandomAgents. NOT used for curriculum progression."""
    dummy_rng = random.Random(0)
    return _eval_suite(
        policy,
        opponents_fn=lambda s: make_opponents(s, n_heuristic=0, mixed=False, mixed_rng=dummy_rng),
        n_games=n_games,
        seed_base=300_000 + seed_offset,
    )


def evaluate_vs_llm(policy: CatanPolicy, llm_model: str, n_games: int = 20) -> float:
    from llm_agent import OllamaAgent
    wins = 0
    for i in range(n_games):
        seed = 200_000 + i
        game = CatanGame(seed=seed)
        rl = RLAgent(pid=0, policy=policy, training=False)
        llm_agents = [OllamaAgent(pid=j, model=llm_model) for j in range(1, 4)]
        agents = [rl, *llm_agents]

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

        if game.winner and game.winner.pid == 0:
            wins += 1
        print(f"  LLM eval game {i+1}/{n_games}: {'WIN' if (game.winner and game.winner.pid==0) else 'loss'}", flush=True)
    return wins / n_games


# ── Training curve plot ───────────────────────────────────────────────────────

def plot_training_curve(log_path: str) -> None:
    """Generate an SVG training-curve and open it in the browser."""
    import os, tempfile, webbrowser

    if not os.path.exists(log_path):
        print("No log found — skipping plot.")
        return

    with open(log_path) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("Log is empty — skipping plot.")
        return

    episodes      = [int(r["episode"])               for r in rows]
    wr_h          = [float(r["vs_heuristic_winrate"]) for r in rows]
    wr_r_raw      = [r.get("vs_random_winrate", "")   for r in rows]
    wr_r          = [float(v) if v else None           for v in wr_r_raw]
    wr_llm_raw    = [r.get("vs_llm_winrate", "")      for r in rows]
    wr_llm        = [float(v) if v else None           for v in wr_llm_raw]
    stages        = [r.get("stage", "")               for r in rows]
    has_random_bl = any(v is not None for v in wr_r)
    has_llm       = any(v is not None for v in wr_llm)

    # ── SVG geometry ──────────────────────────────────────────────────────────
    W, H       = 900, 480
    PAD_L, PAD_R, PAD_T, PAD_B = 72, 40, 40, 60
    plot_w     = W - PAD_L - PAD_R
    plot_h     = H - PAD_T - PAD_B
    max_ep     = max(episodes)
    # y-axis: 0–100 %
    def sx(ep):  return PAD_L + ep / max_ep * plot_w
    def sy(wr):  return PAD_T + (1 - wr) * plot_h

    # Stage background bands
    stage_changes = []
    prev = None
    for ep, st in zip(episodes, stages):
        if st != prev:
            stage_changes.append((ep, st))
            prev = st

    STAGE_COLORS = ["#1a2a3a", "#1a3a2a", "#2a2a1a", "#2a1a2a", "#1a2a2a"]
    band_svg = []
    for k, (ep_start, sname) in enumerate(stage_changes):
        ep_end = stage_changes[k + 1][0] if k + 1 < len(stage_changes) else max_ep
        x1, x2 = sx(ep_start), sx(ep_end)
        color   = STAGE_COLORS[k % len(STAGE_COLORS)]
        band_svg.append(
            f'<rect x="{x1:.1f}" y="{PAD_T}" width="{x2-x1:.1f}" height="{plot_h}" '
            f'fill="{color}" opacity="0.6"/>'
        )
        label_x = (x1 + x2) / 2
        band_svg.append(
            f'<text x="{label_x:.1f}" y="{PAD_T + 14}" text-anchor="middle" '
            f'font-size="10" fill="#88aacc" font-family="monospace">{sname}</text>'
        )

    # Grid lines + y-axis labels
    grid_svg = []
    for pct in range(0, 101, 10):
        y  = sy(pct / 100)
        lw = 1.5 if pct == 25 else 0.5  # highlight 25% (random baseline)
        grid_svg.append(
            f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{PAD_L+plot_w}" y2="{y:.1f}" '
            f'stroke="#334" stroke-width="{lw}"/>'
        )
        grid_svg.append(
            f'<text x="{PAD_L-6}" y="{y+4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#aaa" font-family="monospace">{pct}%</text>'
        )
    # 25% annotation
    grid_svg.append(
        f'<text x="{PAD_L+4}" y="{sy(0.25)-4:.1f}" font-size="9" fill="#557" '
        f'font-family="monospace">random baseline</text>'
    )

    # x-axis labels
    x_ticks = list(range(0, max_ep + 1, max(1, (max_ep // 8 // 100) * 100 or max_ep // 8)))
    for ep in x_ticks:
        x = sx(ep)
        grid_svg.append(
            f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{PAD_T+plot_h}" '
            f'stroke="#334" stroke-width="0.5"/>'
        )
        grid_svg.append(
            f'<text x="{x:.1f}" y="{PAD_T+plot_h+18}" text-anchor="middle" '
            f'font-size="11" fill="#aaa" font-family="monospace">{ep}</text>'
        )

    # Polyline helper
    def polyline(xs, ys, color, sw, dash=""):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        da  = f'stroke-dasharray="{dash}"' if dash else ""
        return (f'<polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="{sw}" stroke-linejoin="round" {da}/>')

    lines_svg = []
    # Heuristic win-rate line
    lines_svg.append(polyline(episodes, wr_h, "#4ea8ff", 2.5))
    # Dots
    for ep, wr in zip(episodes, wr_h):
        lines_svg.append(
            f'<circle cx="{sx(ep):.1f}" cy="{sy(wr):.1f}" r="3" '
            f'fill="#4ea8ff" stroke="#0a0a1a" stroke-width="1"/>'
        )
    # Random baseline line (if present)
    if has_random_bl:
        r_eps = [ep for ep, v in zip(episodes, wr_r) if v is not None]
        r_wrs = [v  for v         in wr_r             if v is not None]
        if r_eps:
            lines_svg.append(polyline(r_eps, r_wrs, "#66dd88", 1.5, dash="3,3"))
            for ep, wr in zip(r_eps, r_wrs):
                lines_svg.append(
                    f'<circle cx="{sx(ep):.1f}" cy="{sy(wr):.1f}" r="2" '
                    f'fill="#66dd88" stroke="#0a0a1a" stroke-width="1"/>'
                )

    # LLM line (if present)
    if has_llm:
        llm_eps = [ep for ep, v in zip(episodes, wr_llm) if v is not None]
        llm_wrs = [v  for v         in wr_llm             if v is not None]
        if llm_eps:
            lines_svg.append(polyline(llm_eps, llm_wrs, "#ff9944", 2.5, dash="6,3"))
            for ep, wr in zip(llm_eps, llm_wrs):
                lines_svg.append(
                    f'<circle cx="{sx(ep):.1f}" cy="{sy(wr):.1f}" r="3" '
                    f'fill="#ff9944" stroke="#0a0a1a" stroke-width="1"/>'
                )

    # Best win-rate annotation
    best_idx = wr_h.index(max(wr_h))
    bx, by   = sx(episodes[best_idx]), sy(wr_h[best_idx])
    lines_svg.append(
        f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="6" fill="none" stroke="#ffe066" stroke-width="2"/>'
    )
    lines_svg.append(
        f'<text x="{bx+9:.1f}" y="{by-6:.1f}" font-size="11" fill="#ffe066" '
        f'font-family="monospace">best {wr_h[best_idx]:.1%}</text>'
    )

    # Legend
    legend = [
        f'<rect x="{W-PAD_R-160}" y="{PAD_T+8}" width="14" height="3" fill="#4ea8ff"/>',
        f'<text x="{W-PAD_R-142}" y="{PAD_T+14}" font-size="11" fill="#ccc" font-family="monospace">vs heuristic</text>',
    ]
    if has_random_bl:
        legend += [
            f'<rect x="{W-PAD_R-160}" y="{PAD_T+26}" width="14" height="3" fill="#66dd88"/>',
            f'<text x="{W-PAD_R-142}" y="{PAD_T+32}" font-size="11" fill="#ccc" font-family="monospace">vs random (diag)</text>',
        ]
    if has_llm:
        legend += [
            f'<rect x="{W-PAD_R-160}" y="{PAD_T+44}" width="14" height="3" fill="#ff9944"/>',
            f'<text x="{W-PAD_R-142}" y="{PAD_T+50}" font-size="11" fill="#ccc" font-family="monospace">vs LLM</text>',
        ]

    svg = f"""<svg width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">
<rect width="{W}" height="{H}" fill="#0d0d1a"/>
{"".join(band_svg)}
{"".join(grid_svg)}
<text x="{W//2}" y="22" text-anchor="middle" font-size="14" font-weight="bold"
      fill="#ddd" font-family="monospace">RL Training Curve — win rate vs 3 heuristic opponents</text>
<text x="{W//2}" y="{H-8}" text-anchor="middle" font-size="11" fill="#888" font-family="monospace">episodes</text>
<text x="14" y="{H//2}" text-anchor="middle" font-size="11" fill="#888" font-family="monospace"
      transform="rotate(-90,14,{H//2})">win rate</text>
{"".join(lines_svg)}
{"".join(legend)}
</svg>"""

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>RL Training Curve</title>
<style>body{{background:#0d0d1a;display:flex;justify-content:center;
             align-items:center;min-height:100vh;margin:0}}</style>
</head><body>{svg}</body></html>"""

    fd, path = tempfile.mkstemp(suffix=".html", prefix="rl_curve_")
    with os.fdopen(fd, "w") as f:
        f.write(html)
    webbrowser.open(f"file://{path}")
    print(f"Training curve → {path}")


# ── Training loop ─────────────────────────────────────────────────────────────

def train(
    num_episodes: int = 2000,
    eval_every: int = 1000,
    llm_eval_every: int = 0,
    llm_model: Optional[str] = None,
    lr: float = 3e-4,
    gamma: float = 0.99,
    checkpoint_dir: str = "checkpoints",
    seed: int = 42,
    no_shaping: bool = False,
    # Opponent mode — at most one of these should be set:
    n_heuristic_override: Optional[int] = None,   # fixed N heuristic per game
    mixed: bool = False,                           # 50/50 random assignment
    # Continuous curriculum (default when neither override is set):
    ramp_steps: int = 50_000,
    cap_schedule: Optional[List[Tuple[int, int]]] = None,  # None → CurriculumConfig default
) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    log_path = "win_rate_log.csv"
    rng = random.Random(seed)
    mixed_rng = random.Random(seed + 1)

    policy = CatanPolicy(input_dim=FEATURE_DIM, hidden=128)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    best_win_rate = 0.0
    csv_rows: List[dict] = []

    # ── Mode setup ────────────────────────────────────────────────────────────
    # Default: continuous curriculum. Override with --heuristic or --mixed.
    use_curriculum = not (n_heuristic_override is not None or mixed)
    scheduler: Optional[CurriculumScheduler] = None

    if use_curriculum:
        cfg = CurriculumConfig(
            ramp_steps=ramp_steps,
            cap_schedule=cap_schedule or CurriculumConfig().cap_schedule,
        )
        scheduler = CurriculumScheduler(cfg, seed=seed)
        mode_desc = f"curriculum (ramp={ramp_steps:,})"
    elif mixed:
        mode_desc = "mixed(50/50)"
    else:
        nh = n_heuristic_override
        mode_desc = f"{nh}H+{3-nh}R"

    print(f"Training {num_episodes} episodes | mode: {mode_desc} | eval every {eval_every} | lr={lr}")
    print(f"Checkpoint dir: {checkpoint_dir}/  |  Log: {log_path}")
    print()

    CSV_FIELDS = [
        "episode", "alpha", "rolling_avg_heuristic",
        "vs_heuristic_winrate", "vs_heuristic_avg_vp", "vs_heuristic_top2_rate",
        "vs_random_winrate", "vs_random_avg_vp",
        "vs_llm_winrate",
    ]

    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        ep_seed = rng.randint(0, 99_999)

        if use_curriculum:
            opponents = scheduler.make_opponents(step=ep, game_seed=ep_seed)
        elif mixed:
            opponents = make_opponents(ep_seed, n_heuristic=0, mixed=True, mixed_rng=mixed_rng)
        else:
            opponents = make_opponents(ep_seed, n_heuristic=n_heuristic_override)

        won, rl_agent, _ = run_one_game(policy, seed=ep_seed, opponents=opponents, training=True, gamma=gamma)

        lp, vs, rw = rl_agent.finish_episode(won)
        if no_shaping:
            rw = [0.0] * (len(rw) - 1) + rw[-1:]

        loss = reinforce_update(optimizer, lp, vs, rw, gamma)

        # Progress line
        elapsed = time.time() - t0
        rate    = ep / elapsed
        eta     = (num_episodes - ep) / rate if rate > 0 else 0
        curr_tag = f"  {scheduler.label(ep)}" if use_curriculum else ""
        print(
            f"\r  ep {ep:5d}/{num_episodes}  {'WIN' if won else 'loss'}  "
            f"[{opponent_label(opponents)}]{curr_tag}  "
            f"loss={loss:+.3f}  {rate:.1f} g/s  ETA {eta/60:.0f}m",
            end="", flush=True,
        )

        if ep % eval_every == 0:
            print()

            # Primary benchmark: vs heuristic (drives best-checkpoint selection)
            h_metrics = evaluate_vs_heuristic(policy, n_games=500, seed_offset=ep)
            # Diagnostic: vs random (monitor baseline competence, NOT used for curriculum)
            r_metrics = evaluate_vs_random(policy, n_games=50, seed_offset=ep)

            curr_metrics = scheduler.get_metrics(ep) if use_curriculum else {"alpha": 1.0, "rolling_avg_heuristic": 0.0}
            alpha = curr_metrics["alpha"]
            avg_h = curr_metrics["rolling_avg_heuristic"]

            print(
                f"  [ep={ep}]  α={alpha:.3f}  H̄={avg_h:.2f}"
                f"  vs_heuristic={h_metrics['win_rate']:.2%}(vp={h_metrics['avg_vp']:.1f} top2={h_metrics['top2_rate']:.2%})"
                f"  vs_random={r_metrics['win_rate']:.2%}(vp={r_metrics['avg_vp']:.1f})",
                flush=True,
            )

            if use_curriculum:
                dist = curr_metrics.get("h_distribution", {})
                print(f"  H-dist: {dist}", flush=True)

            wr_llm = float("nan")
            if llm_model and llm_eval_every > 0 and ep % llm_eval_every == 0:
                print(f"  [ep={ep}] running LLM eval ({llm_model})…", flush=True)
                wr_llm = evaluate_vs_llm(policy, llm_model, n_games=20)
                print(f"  [ep={ep}] vs_llm={wr_llm:.2%}", flush=True)

            csv_rows.append({
                "episode":                   ep,
                "alpha":                     f"{alpha:.4f}",
                "rolling_avg_heuristic":     f"{avg_h:.3f}",
                "vs_heuristic_winrate":      f"{h_metrics['win_rate']:.4f}",
                "vs_heuristic_avg_vp":       f"{h_metrics['avg_vp']:.3f}",
                "vs_heuristic_top2_rate":    f"{h_metrics['top2_rate']:.4f}",
                "vs_random_winrate":         f"{r_metrics['win_rate']:.4f}",
                "vs_random_avg_vp":          f"{r_metrics['avg_vp']:.3f}",
                "vs_llm_winrate":            f"{wr_llm:.4f}" if not (wr_llm != wr_llm) else "",
            })
            with open(log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                w.writerows(csv_rows)

            # Save checkpoint; update best using primary benchmark only
            policy.save(os.path.join(checkpoint_dir, f"rl_episode_{ep}.pt"))
            if h_metrics["win_rate"] > best_win_rate:
                best_win_rate = h_metrics["win_rate"]
                policy.save(os.path.join(checkpoint_dir, "rl_best.pt"))
                print(f"  *** New best: {best_win_rate:.2%} vs heuristic → rl_best.pt ***")

    print(f"\nDone. Best win rate vs heuristic: {best_win_rate:.2%}")
    policy.save(os.path.join(checkpoint_dir, "rl_final.pt"))
    print(f"Final checkpoint: {checkpoint_dir}/rl_final.pt")
    print(f"Win-rate log:     {log_path}")
    plot_training_curve(log_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Train RL Catan agent")
    p.add_argument("--games", type=int, default=2000, help="Training episodes")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--llm-eval-every", type=int, default=0,
                   help="Evaluate vs LLM every N episodes (0 = never during training)")
    p.add_argument("--vs-llm", metavar="MODEL", default=None,
                   help="Ollama model to evaluate against (e.g. llama3.1:8b)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-shaping", action="store_true",
                   help="Disable VP-shaping rewards (sparse reward only)")
    # Opponent mode — mutually exclusive; default is continuous curriculum
    opp = p.add_mutually_exclusive_group()
    opp.add_argument("--heuristic", type=int, metavar="N", default=None,
                     help="Override curriculum: always use N heuristic opponents (0–3).")
    opp.add_argument("--mixed", action="store_true",
                     help="Override curriculum: assign each seat 50/50 heuristic/random.")
    # Curriculum tuning
    p.add_argument("--ramp-steps", type=int, default=50_000,
                   help="Episodes to ramp alpha from 0→1 (default 50,000).")
    p.add_argument("--cap-thresholds", type=int, nargs=3, metavar=("A", "B", "C"),
                   default=None,
                   help="Step thresholds for heuristic caps 1,2,3 (default: 0 10000 30000).")
    args = p.parse_args()

    if args.heuristic is not None and not 0 <= args.heuristic <= 3:
        p.error("--heuristic must be between 0 and 3")

    cap_schedule = None
    if args.cap_thresholds:
        a, b, c = args.cap_thresholds
        cap_schedule = [(a, 1), (b, 2), (c, 3)]

    train(
        num_episodes=args.games,
        eval_every=args.eval_every,
        llm_eval_every=args.llm_eval_every,
        llm_model=args.vs_llm,
        lr=args.lr,
        gamma=args.gamma,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        no_shaping=args.no_shaping,
        n_heuristic_override=args.heuristic,
        mixed=args.mixed,
        ramp_steps=args.ramp_steps,
        cap_schedule=cap_schedule,
    )


if __name__ == "__main__":
    main()
