"""Train the RL Catan agent via REINFORCE with baseline."""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.utils as nn_utils
from torch.distributions import Categorical

from agents import RandomAgent
from heuristic_agent import HeuristicAgent
from game import CatanGame, Phase
from rl_policy import CatanPolicy, FEATURE_DIM, N_ACTIONS
from rl_gnn import GNNCatanPolicy
from rl_agent import RLAgent
from curriculum import CurriculumConfig, CurriculumScheduler

# ── Entropy floor hyperparameters (training only) ────────────────────────────
# Vertex floor uses a NORMALISED threshold: H / log(avg_mask_size) < floor triggers.
# The old absolute threshold (0.75*log(54)=2.99) always fired because avg_mask≈1.6,
# making max achievable entropy only log(1.6)≈0.47. Fixed by data at ep 38k.
VERTEX_ENT_LAMBDA:     float = 0.05
VERTEX_ENT_NORM_FLOOR: float = 0.30   # H_norm < 0.30 → collapsing (data shows ~0.45–0.51)

TYPE_ENT_THRESHOLD:   float = 0.60 * math.log(N_ACTIONS)     # ≈ 1.44 for 11 types
TYPE_ENT_LAMBDA:      float = 0.10   # raised from 0.03: BC fine-tuning needs stronger floor
KL_LAMBDA:            float = 1.0    # weight for KL(live || bc_reference) regularisation

# ── Mini-batch accumulation ───────────────────────────────────────────────────
BATCH_EPISODES: int = 12   # episodes to accumulate before each gradient update

# ── ε-Greedy heuristic teacher ────────────────────────────────────────────────
EPS_RAMP_STEPS: int = 25_000   # episodes to decay epsilon from 1.0 → 0.0


def epsilon_schedule(ep: int, ramp_steps: int = EPS_RAMP_STEPS) -> float:
    """Linear decay from 1.0 → 0.0 over ramp_steps episodes."""
    return max(0.0, 1.0 - ep / max(ramp_steps, 1))


# ── Metrics aggregator ────────────────────────────────────────────────────────

class MetricsAggregator:
    """Collects per-episode metrics and update-info dicts over a checkpoint window.

    Call record() after each training step, build_report() at each eval
    checkpoint, then reset() to start the next window.
    """

    def __init__(self) -> None:
        self._episodes:    List[dict] = []
        self._update_info: List[dict] = []

    def record_episode(self, ep_metrics: dict) -> None:
        """Call after every episode (every game)."""
        self._episodes.append(ep_metrics)

    def record_update(self, update_info: dict) -> None:
        """Call after every gradient step (every BATCH_EPISODES games)."""
        self._update_info.append(update_info)

    def record(self, ep_metrics: dict, update_info: dict) -> None:
        """Legacy single-call interface (kept for compatibility)."""
        self._episodes.append(ep_metrics)
        self._update_info.append(update_info)

    def reset(self) -> None:
        self._episodes.clear()
        self._update_info.clear()

    def build_report(self) -> Dict[str, float]:
        """Aggregate scalar metrics across the window. Returns flat dict of means."""
        if not self._episodes:
            return {}

        report: Dict[str, float] = {}

        # Episode metrics (floats and ints only)
        numeric_keys = [k for k, v in self._episodes[0].items()
                        if isinstance(v, (int, float))]
        for k in numeric_keys:
            vals = [ep[k] for ep in self._episodes]
            report[k] = sum(vals) / len(vals)

        # Update-info metrics
        if self._update_info:
            ui_keys = [k for k, v in self._update_info[0].items()
                       if isinstance(v, float)]
            for k in ui_keys:
                vals = [u.get(k, 0.0) for u in self._update_info]
                report[f"train_{k}"] = sum(vals) / len(vals)
                if len(vals) > 1:
                    mean = report[f"train_{k}"]
                    report[f"train_{k}_std"] = math.sqrt(
                        sum((v - mean) ** 2 for v in vals) / len(vals)
                    )

        return report

    @staticmethod
    def print_report(report: Dict[str, float]) -> None:
        print("\n  === Policy Diagnostics ===")
        type_n2 = report.get("type_ent_norm2", 0)
        v_n2    = report.get("vertex_ent_norm2", 0)
        e_n2    = report.get("edge_ent_norm2", 0)
        print(f"  Type   ent (norm2):   {type_n2:.3f}"
              f"  [mask≈{report.get('type_avg_mask', 0):.1f}]"
              f"  {'⚠ COLLAPSING' if type_n2 < 0.30 else 'ok'}")
        print(f"  Vertex ent (norm2):   {v_n2:.3f}"
              f"  [mask≈{report.get('vertex_avg_mask', 0):.1f}  util={report.get('head_util_vertex', 0):.2f}]"
              f"  {'⚠ COLLAPSING' if v_n2 < 0.30 and report.get('head_util_vertex', 0) > 0.05 else 'ok'}")
        print(f"  Edge   ent (norm2):   {e_n2:.3f}"
              f"  [mask≈{report.get('edge_avg_mask', 0):.1f}  util={report.get('head_util_edge', 0):.2f}]"
              f"  {'⚠ COLLAPSING' if e_n2 < 0.30 and report.get('head_util_edge', 0) > 0.05 else 'ok'}")
        print(f"  Head util  V={report.get('head_util_vertex', 0):.2f}"
              f"  E={report.get('head_util_edge', 0):.2f}"
              f"  W={report.get('head_util_want', 0):.2f}")
        print(f"  Unique vertex ratio:  {report.get('unique_vertex_ratio', 0):.3f}")
        print(f"  Unique edge ratio:    {report.get('unique_edge_ratio', 0):.3f}")
        print(f"  Action diversity:     {report.get('action_diversity', 0):.1f} / 11")
        if "train_mean_advantage" in report:
            print(f"  Mean advantage:       {report['train_mean_advantage']:.4f}"
                  f"  (std={report.get('train_std_advantage', 0):.4f})")
            print(f"  Actor loss:           {report.get('train_actor_loss', 0):.4f}")
            print(f"  Critic loss:          {report.get('train_critic_loss', 0):.4f}")
            print(f"  Entropy bonus:        {report.get('train_entropy_bonus', 0):.4f}")
            print(f"  Type floor loss:      {report.get('train_type_floor_loss', 0):.4f}")
            print(f"  Vertex floor loss:    {report.get('train_vertex_floor_loss', 0):.4f}")
        print()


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
    epsilon: float = 0.0,
) -> Tuple[bool, RLAgent]:
    """Play one full game: RL (seat 0) vs the provided opponent agents.
    Returns (rl_won, rl_agent_with_episode_buffer)."""
    game = CatanGame(seed=seed)
    rl = RLAgent(pid=0, policy=policy, training=training, gamma=gamma)
    rl.epsilon = epsilon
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

    # Snapshot post-setup state so reward deltas start from here, not from 0
    if training:
        rl.initialize_reward_state(game)

    # Main loop
    MAX_STEPS = 3000
    steps = 0
    n_turns = 0   # counts completed full turns (ROLL phases)
    while game.phase != Phase.GAME_OVER and steps < MAX_STEPS:
        steps += 1
        phase = game.phase

        if phase == Phase.ROLL:
            n_turns += 1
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
    return won, rl, game, n_turns



# ── REINFORCE update ──────────────────────────────────────────────────────────

# ── PPO hyperparameters ───────────────────────────────────────────────────────
PPO_EPOCHS:       int   = 4     # gradient steps per collected batch
CLIP_EPS:         float = 0.2   # probability ratio clip bound
N_STEP_RETURNS:   int   = 20    # bootstrap horizon; reduces critic noise vs full MC
SNAPSHOT_EVERY:   int   = 5_000 # save a frozen self-play snapshot every N episodes
SNAPSHOT_POOL_MAX: int  = 5     # keep at most this many snapshots in memory
SELF_PLAY_ALPHA:  float = 0.3   # probability of RL_SNAPSHOT for non-heuristic slots


def compute_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    """Full Monte Carlo returns (kept for backward compat; ppo_update uses n-step)."""
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.tensor(returns, dtype=torch.float32)


def compute_nstep_returns(
    rewards: List[float],
    values:  torch.Tensor,   # (T,) detached value estimates for bootstrapping
    gamma:   float,
    n:       int = N_STEP_RETURNS,
) -> torch.Tensor:
    """n-step bootstrapped returns.

    G_t = r_t + γr_{t+1} + … + γ^{n-1}r_{t+n-1} + γ^n V(s_{t+n})

    Episode boundaries within the concatenated batch are not tracked; the
    ~1% of steps within n steps of a boundary get a slightly wrong bootstrap,
    which is an acceptable approximation for batch sizes of ~1200 steps.
    """
    T = len(rewards)
    returns = torch.zeros(T)
    for t in range(T):
        G = 0.0
        horizon = min(n, T - t)
        for k in range(horizon):
            G += (gamma ** k) * rewards[t + k]
        if t + n < T:
            G += (gamma ** n) * values[t + n].item()
        returns[t] = G
    return returns


def reinforce_update(
    optimizer: torch.optim.Optimizer,
    log_probs: List[torch.Tensor],
    values: List[torch.Tensor],
    rewards: List[float],
    gamma: float,
    entropies: Optional[List[torch.Tensor]] = None,
    vertex_ents: Optional[List[torch.Tensor]] = None,
    type_ents: Optional[List[torch.Tensor]] = None,
    vertex_avg_mask: float = 2.0,
    entropy_coef: float = 0.01,
    value_coef: float = 0.1,
    # KL regularisation against a frozen BC reference policy
    policy: Optional["CatanPolicy"] = None,
    bc_ref_policy: Optional["CatanPolicy"] = None,
    states: Optional[List[torch.Tensor]] = None,
) -> Dict[str, float]:
    """REINFORCE-with-baseline gradient step over a mini-batch of episodes.

    Accepts concatenated sequences from BATCH_EPISODES episodes.
    Optional KL regularisation anchors the live policy to a frozen BC reference,
    preventing catastrophic forgetting of the behavioural-cloning prior.
    Returns a dict with loss breakdown for diagnostic logging.
    """
    _zero = {"loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0,
             "entropy_bonus": 0.0, "vertex_floor_loss": 0.0, "type_floor_loss": 0.0,
             "kl_loss": 0.0,
             "mean_advantage": 0.0, "std_advantage": 0.0,
             "mean_value": 0.0, "mean_return": 0.0}
    if not log_probs:
        return _zero

    returns = compute_returns(rewards, gamma)
    lp = torch.stack(log_probs)
    v  = torch.stack(values)

    advantages = returns - v.detach()
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    actor_loss  = -(lp * advantages).mean()
    critic_loss = ((returns - v) ** 2).mean()

    if entropies:
        entropy = torch.stack(entropies).mean()
    else:
        entropy = -lp.exp().clamp(1e-9).log().mul(lp.exp()).mean()

    entropy_bonus = entropy_coef * entropy
    loss = actor_loss + value_coef * critic_loss - entropy_bonus

    # Type-head entropy floor — prevents type distribution collapsing to end_turn.
    # Threshold uses full N_ACTIONS count intentionally: pushes exploration into
    # legal types other than end_turn even when the mask is tight.
    type_floor_loss = torch.tensor(0.0)
    if type_ents:
        type_ent_mean = torch.stack(type_ents).mean()
        type_shortfall = TYPE_ENT_THRESHOLD - type_ent_mean
        if type_shortfall.item() > 0:
            type_floor_loss = TYPE_ENT_LAMBDA * type_shortfall
            loss = loss + type_floor_loss

    # Vertex entropy floor — normalised: H / log(avg_mask) must stay above VERTEX_ENT_NORM_FLOOR.
    # The old absolute threshold (2.99) always fired because avg_mask≈1.6 → max H≈0.47.
    # Now threshold = VERTEX_ENT_NORM_FLOOR * log(avg_mask), which is actually achievable.
    vertex_floor_loss = torch.tensor(0.0)
    if vertex_ents:
        vert_ent_mean   = torch.stack(vertex_ents).mean()
        norm_threshold  = VERTEX_ENT_NORM_FLOOR * math.log(max(vertex_avg_mask, 2.0))
        shortfall       = norm_threshold - vert_ent_mean
        if shortfall.item() > 0:
            vertex_floor_loss = VERTEX_ENT_LAMBDA * shortfall
            loss = loss + vertex_floor_loss

    # KL regularisation — anchors live policy to frozen BC reference.
    # Prevents catastrophic forgetting when fine-tuning after behavioural cloning.
    # KL(live || ref) is computed over the type head on all batch states.
    kl_loss = torch.tensor(0.0)
    if policy is not None and bc_ref_policy is not None and states:
        states_t = torch.stack(states)                           # (N, FEATURE_DIM)
        with torch.no_grad():
            ref_logits, _, _ = bc_ref_policy.forward_type(states_t)
        live_logits, _, _ = policy.forward_type(states_t)       # grad enabled
        live_log_p = torch.log_softmax(live_logits, dim=-1)
        ref_log_p  = torch.log_softmax(ref_logits,  dim=-1)
        kl_loss    = (live_log_p.exp() * (live_log_p - ref_log_p)).sum(dim=-1).mean()
        loss       = loss + KL_LAMBDA * kl_loss

    optimizer.zero_grad()
    loss.backward()
    # Clip actor and critic parameter groups independently so the critic's
    # larger raw gradients don't crowd out the actor during joint clipping.
    nn_utils.clip_grad_norm_(optimizer.param_groups[0]["params"], max_norm=0.5)   # actor
    if len(optimizer.param_groups) > 1:
        nn_utils.clip_grad_norm_(optimizer.param_groups[1]["params"], max_norm=1.0)  # critic
    optimizer.step()
    adv_std = advantages.std().item() if len(advantages) > 1 else 0.0
    return {
        "loss":                loss.item(),
        "actor_loss":          actor_loss.item(),
        "critic_loss":         critic_loss.item(),
        "entropy_bonus":       entropy_bonus.item(),
        "type_floor_loss":     type_floor_loss.item(),
        "vertex_floor_loss":   vertex_floor_loss.item(),
        "kl_loss":             kl_loss.item(),
        "mean_advantage":      advantages.mean().item(),
        "std_advantage":       adv_std,
        "mean_value":          v.mean().item(),
        "mean_return":         returns.mean().item(),
    }


# ── PPO update ────────────────────────────────────────────────────────────────

def ppo_update(
    policy,
    optimizer: torch.optim.Optimizer,
    ppo_data:      dict,           # accumulated per-step trajectory data
    old_log_probs: List[torch.Tensor],
    old_values:    List[torch.Tensor],
    rewards:       List[float],
    gamma:         float,
    clip_eps:      float = CLIP_EPS,
    ppo_epochs:    int   = PPO_EPOCHS,
    entropy_coef:  float = 0.01,
    value_coef:    float = 0.1,
) -> Dict[str, float]:
    """PPO-clip update.  K gradient steps on the same collected batch.

    Clipping prevents any single batch from shifting the type distribution
    more than clip_eps — the mechanism that prevents catastrophic forgetting
    of the BC prior under REINFORCE.
    """
    if not old_log_probs:
        return {"loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0,
                "entropy_bonus": 0.0, "type_floor_loss": 0.0,
                "vertex_floor_loss": 0.0, "kl_loss": 0.0, "clip_frac": 0.0,
                "mean_advantage": 0.0, "std_advantage": 0.0,
                "mean_value": 0.0, "mean_return": 0.0}

    old_lp = torch.stack(old_log_probs).detach()
    old_v  = torch.stack(old_values).detach()
    # n-step bootstrapped returns: much lower variance than full MC
    returns    = compute_nstep_returns(rewards, old_v, gamma, n=N_STEP_RETURNS)
    advantages = returns - old_v
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    N = len(old_log_probs)
    states          = ppo_data["states"]           # List[Tensor] x_global
    type_idxs       = ppo_data["type_idxs"]        # List[int]
    param_idxs      = ppo_data["param_idxs"]        # List[int]  (-1=no param)
    param_keys      = ppo_data["param_keys"]        # List[str|None]
    type_masks_list = ppo_data["type_masks"]        # List[Tensor (11,)]
    param_masks_list= ppo_data["param_masks"]       # List[Tensor|None]
    gnn_tf          = ppo_data.get("gnn_tile_feats", [])
    gnn_vf          = ppo_data.get("gnn_vertex_feats", [])
    is_gnn          = len(gnn_tf) == N

    # Stack type masks for vectorised masking
    type_masks_t = torch.stack(type_masks_list)      # (N, 11) bool

    if is_gnn:
        from rl_gnn import get_topology
        topo     = get_topology()
        x_batch  = torch.stack(states)
        tf_batch = torch.stack(gnn_tf)
        vf_batch = torch.stack(gnn_vf)
    else:
        x_batch = torch.stack(states)

    last_info: Dict[str, float] = {}

    for _ in range(ppo_epochs):
        # ── Batched Phase 1: backbone + type head ─────────────────────────────
        if is_gnn:
            h_batch, val_batch, v_emb_batch, tf_out = policy.encode_batch(
                x_batch, tf_batch, vf_batch, topo
            )
        else:
            h_batch, val_batch, _, _ = policy.encode_batch(x_batch)
            v_emb_batch = None

        # Type log-probs (vectorised)
        type_logits_batch = policy.type_head(h_batch)             # (N, 11)
        type_logits_batch = type_logits_batch.masked_fill(~type_masks_t, float("-inf"))
        type_log_probs    = torch.log_softmax(type_logits_batch, dim=-1)  # (N, 11)
        type_idxs_t       = torch.tensor(type_idxs, dtype=torch.long)
        type_lp_batch     = type_log_probs[torch.arange(N), type_idxs_t]  # (N,)

        # Parameter log-probs (per spatial head, vectorised by head type)
        param_lp_batch = torch.zeros(N)

        for head_key, head_dim in [("vertex", 54), ("edge", 72), ("tile", 19),
                                    ("want", 5), ("victim", 4)]:
            idx = [i for i in range(N) if param_keys[i] == head_key and param_idxs[i] >= 0]
            if not idx:
                continue
            idx_t  = torch.tensor(idx, dtype=torch.long)
            pi_t   = torch.tensor([param_idxs[i] for i in idx], dtype=torch.long)
            pm_t   = torch.stack([param_masks_list[i] for i in idx])  # (M, head_dim)
            ti_sub = [type_idxs[i] for i in idx]

            if head_key in ("vertex", "edge", "tile") and is_gnn:
                v_sub = v_emb_batch[idx_t]                             # (M, 54, 32)
                # Batch-score each head
                act_embs = policy.action_embedding(torch.tensor(ti_sub))  # (M, 16)
                if head_key == "vertex":
                    te = act_embs.unsqueeze(1).expand(-1, 54, -1)
                    logits = policy.vertex_scorer(torch.cat([v_sub, te], dim=-1)).squeeze(-1)
                elif head_key == "edge":
                    e_v1 = v_sub[:, topo.edge_v1, :]   # (M, 72, 32)
                    e_v2 = v_sub[:, topo.edge_v2, :]
                    e_emb = (e_v1 + e_v2) / 2.0
                    te = act_embs.unsqueeze(1).expand(-1, 72, -1)
                    logits = policy.edge_scorer(torch.cat([e_emb, te], dim=-1)).squeeze(-1)
                else:  # tile
                    tf_sub = tf_out[idx_t]             # (M, 19, 8)
                    te = act_embs.unsqueeze(1).expand(-1, 19, -1)
                    logits = policy.tile_scorer(torch.cat([tf_sub, te], dim=-1)).squeeze(-1)
            else:
                # Non-spatial head (want/victim) or MLP spatial: per-sample forward
                logits_list = []
                for i in idx:
                    if is_gnn:
                        lgt = policy.forward_param(
                            h_batch[i], v_emb_batch[i], tf_out[i], type_idxs[i], topo
                        )
                    else:
                        lgt = policy.forward_param(h_batch[i], type_idxs[i])
                    logits_list.append(lgt if lgt is not None else torch.zeros(head_dim))
                logits = torch.stack(logits_list)  # (M, head_dim)

            logits = logits.masked_fill(~pm_t, float("-inf"))
            lp     = torch.log_softmax(logits, dim=-1)
            param_lp_batch[idx_t] = lp[torch.arange(len(idx)), pi_t]

        new_lp = type_lp_batch + param_lp_batch                      # (N,)

        # ── PPO clip ─────────────────────────────────────────────────────────
        ratio  = torch.exp(new_lp - old_lp)
        surr1  = ratio * advantages
        surr2  = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
        actor_loss  = -torch.min(surr1, surr2).mean()
        critic_loss = ((returns - val_batch) ** 2).mean()
        clip_frac   = ((ratio - 1).abs() > clip_eps).float().mean().item()

        # Entropy from NEW policy (fresh each epoch — no stale-graph issue)
        new_type_entropy = Categorical(
            logits=type_logits_batch.masked_fill(~type_masks_t, float("-inf"))
        ).entropy().mean()
        entropy_bonus = entropy_coef * new_type_entropy

        loss = actor_loss + value_coef * critic_loss - entropy_bonus

        # Type floor loss (uses fresh entropy computed above)
        type_floor_loss = torch.tensor(0.0)
        t_shortfall = TYPE_ENT_THRESHOLD - new_type_entropy
        if t_shortfall.item() > 0:
            type_floor_loss = TYPE_ENT_LAMBDA * t_shortfall
            loss = loss + type_floor_loss

        # Vertex floor loss: skip in PPO (entropy comes via per-step re-computation;
        # vertex spatial entropy is naturally preserved by clipping, not a separate floor)
        vertex_floor_loss = torch.tensor(0.0)

        optimizer.zero_grad()
        loss.backward()
        nn_utils.clip_grad_norm_(optimizer.param_groups[0]["params"], max_norm=0.5)
        if len(optimizer.param_groups) > 1:
            nn_utils.clip_grad_norm_(optimizer.param_groups[1]["params"], max_norm=1.0)
        optimizer.step()

        adv_std = advantages.std().item() if N > 1 else 0.0
        last_info = {
            "loss":              loss.item(),
            "actor_loss":        actor_loss.item(),
            "critic_loss":       critic_loss.item(),
            "entropy_bonus":     entropy_bonus.item(),
            "type_floor_loss":   type_floor_loss.item(),
            "vertex_floor_loss": vertex_floor_loss.item(),
            "kl_loss":           0.0,
            "clip_frac":         clip_frac,
            "mean_advantage":    advantages.mean().item(),
            "std_advantage":     adv_std,
            "mean_value":        old_v.mean().item(),
            "mean_return":       returns.mean().item(),
        }

    return last_info


# ── Evaluation ────────────────────────────────────────────────────────────────

def _eval_suite(policy: CatanPolicy, opponents_fn, n_games: int, seed_base: int) -> dict:
    """Run n_games eval games and return win_rate, avg_vp, top2_rate,
    plus enhanced diagnostics: VP std/min/median/max and avg game length."""
    wins = top2s = total_turns = 0
    all_vps: List[float] = []
    for i in range(n_games):
        seed = seed_base + i
        _, _, game, n_turns = run_one_game(policy, seed, opponents_fn(seed), training=False)
        rl_vp   = game.players[0].victory_points(game.board)
        opp_vps = [game.players[p].victory_points(game.board) for p in range(1, 4)]
        won     = game.winner is not None and game.winner.pid == 0
        top2    = sum(1 for v in opp_vps if v > rl_vp) <= 1
        wins        += won
        top2s       += top2
        total_turns += n_turns
        all_vps.append(float(rl_vp))

    avg_vp = sum(all_vps) / n_games
    vp_std = math.sqrt(sum((v - avg_vp) ** 2 for v in all_vps) / n_games)
    all_vps_sorted = sorted(all_vps)
    return {
        "win_rate":  wins  / n_games,
        "avg_vp":    avg_vp,
        "top2_rate": top2s / n_games,
        "vp_std":    vp_std,
        "vp_min":    all_vps_sorted[0],
        "vp_median": all_vps_sorted[n_games // 2],
        "vp_max":    all_vps_sorted[-1],
        "avg_turns": total_turns / n_games,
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


def evaluate_vs_random(policy: CatanPolicy, n_games: int = 200, seed_offset: int = 0) -> dict:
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


# ── Entropy coefficient schedule ─────────────────────────────────────────────

def entropy_schedule(ep: int, warmup: int = 10_000) -> float:
    """Linearly decay entropy_coef from 0.05 → 0.005 over `warmup` episodes.

    Faster decay than before: by 10k episodes the agent should begin exploiting
    learned structure rather than exploring uniformly.
    """
    t = min(1.0, ep / max(warmup, 1))
    return 0.05 + t * (0.005 - 0.05)   # 0.05 → 0.005


# ── Training loop ─────────────────────────────────────────────────────────────

def train(
    num_episodes: int = 2000,
    eval_every: int = 1000,
    llm_eval_every: int = 0,
    llm_model: Optional[str] = None,
    lr: float = 3e-4,
    gamma: float = 0.995,
    checkpoint_dir: str = "checkpoints",
    resume: Optional[str] = None,           # path to a .pt file to resume from
    entropy_start_ep: int = 0,             # offset for entropy schedule (use ~10000 when resuming)
    seed: int = 42,
    no_shaping: bool = False,
    # Opponent mode — at most one of these should be set:
    n_heuristic_override: Optional[int] = None,   # fixed N heuristic per game
    mixed: bool = False,                           # 50/50 random assignment
    # Continuous curriculum (default when neither override is set):
    ramp_steps: int = 80_000,
    cap_schedule: Optional[List[Tuple[int, int]]] = None,  # None → CurriculumConfig default
    # ε-Greedy heuristic teacher
    eps_ramp_steps: int = EPS_RAMP_STEPS,
    # KL regularisation: path to a frozen BC reference policy (.pt file)
    bc_reference: Optional[str] = None,
    # Architecture: use GNN policy instead of flat MLP
    use_gnn: bool = False,
    # PPO hyperparameters
    ppo_epochs: int   = PPO_EPOCHS,
    clip_eps:   float = CLIP_EPS,
    # Self-play
    self_play:        bool           = False,
    snapshot_anchor:  Optional[str]  = None,  # path to a fixed .pt to always keep in pool
) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    log_path = "win_rate_log.csv"
    rng = random.Random(seed)
    mixed_rng = random.Random(seed + 1)

    if resume:
        policy = (GNNCatanPolicy.load(resume, hidden=128) if use_gnn
                  else CatanPolicy.load(resume, input_dim=FEATURE_DIM, hidden=128))
        policy.train()
        arch = "GNN" if use_gnn else "MLP"
        print(f"Resumed {arch} policy from: {resume}")
    else:
        policy = GNNCatanPolicy(hidden=128) if use_gnn else CatanPolicy(input_dim=FEATURE_DIM, hidden=128)
        arch   = "GNN" if use_gnn else "MLP"
        print(f"Initialised fresh {arch} policy")
    critic_params = list(policy.critic_head.parameters())
    actor_params  = [p for n, p in policy.named_parameters() if "critic_head" not in n]
    optimizer = torch.optim.Adam([
        {"params": actor_params,  "lr": lr},
        {"params": critic_params, "lr": lr * 4},   # critic learns 4x faster than actor
    ])

    # Load frozen BC reference policy for KL regularisation (optional)
    bc_ref = None
    if bc_reference:
        bc_ref = (GNNCatanPolicy.load(bc_reference, hidden=128) if use_gnn
                  else CatanPolicy.load(bc_reference, input_dim=FEATURE_DIM, hidden=128))
        bc_ref.eval()
        for p in bc_ref.parameters():
            p.requires_grad_(False)
        print(f"BC reference loaded (frozen): {bc_reference}  KL_LAMBDA={KL_LAMBDA}")

    best_win_rate   = 0.0
    best_vs_random  = 0.0            # tracks best vs_random for best_random.pt
    last_eval_vs_random = 0.0        # most recent vs_random eval; fed to curriculum gate

    # When resuming, append to the existing log rather than overwriting it.
    csv_rows: List[dict] = []
    if resume and os.path.exists(log_path):
        with open(log_path, newline="") as f:
            csv_rows = list(csv.DictReader(f))
        print(f"Appending to existing log: {log_path} ({len(csv_rows)} existing rows)")
    aggregator = MetricsAggregator()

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
    print(f"Batch size: {BATCH_EPISODES} episodes/update | entropy warmup: 20k episodes")
    print(f"Checkpoint dir: {checkpoint_dir}/  |  Log: {log_path}")
    print()

    # ── PPO batch accumulators ────────────────────────────────────────────────
    batch_lp:   List = []   # old log probs (frozen after collection)
    batch_vs:   List = []   # old value estimates (frozen)
    batch_rw:   List = []   # rewards
    batch_ent:  List = []   # joint entropies (for entropy bonus)
    batch_hents: dict = {"vertex": [], "type": []}
    batch_vertex_avg_masks: List = []
    # PPO per-step data (accumulated across episodes, merged into one dict)
    batch_ppo: dict = {"states": [], "type_idxs": [], "param_idxs": [],
                       "param_keys": [], "type_masks": [], "param_masks": [],
                       "gnn_tile_feats": [], "gnn_vertex_feats": []}
    update_info: dict = {}

    # ── Self-play snapshot pool ───────────────────────────────────────────────
    import copy
    snapshot_pool: list = []   # frozen in-memory policy snapshots (rolling)
    # Load the anchor snapshot once and keep it permanently in the pool.
    # It occupies one slot but is never evicted, so the rolling pool effectively
    # has SNAPSHOT_POOL_MAX - 1 rotating slots alongside it.
    _anchor_snap = None
    if snapshot_anchor:
        _anchor_snap = (GNNCatanPolicy.load(snapshot_anchor, hidden=128) if use_gnn
                        else CatanPolicy.load(snapshot_anchor, input_dim=FEATURE_DIM, hidden=128))
        _anchor_snap.eval()
        for p_param in _anchor_snap.parameters():
            p_param.requires_grad_(False)
        snapshot_pool.append(_anchor_snap)
        print(f"  Anchor snapshot loaded: {snapshot_anchor}  (permanent in self-play pool)")

    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        ep_seed = rng.randint(0, 99_999)

        # Save a frozen snapshot every SNAPSHOT_EVERY episodes
        if self_play and ep % SNAPSHOT_EVERY == 0:
            snap = copy.deepcopy(policy)
            snap.eval()
            for p_param in snap.parameters():
                p_param.requires_grad_(False)
            snapshot_pool.append(snap)
            # Evict oldest non-anchor snapshot when pool is full
            while len(snapshot_pool) > SNAPSHOT_POOL_MAX:
                # pop(1) skips index 0 (anchor) if present; pop(0) otherwise
                evict_idx = 1 if (_anchor_snap is not None and
                                   len(snapshot_pool) > 1) else 0
                snapshot_pool.pop(evict_idx)
            print(f"\n  [self-play] snapshot saved  pool={len(snapshot_pool)}")

        if use_curriculum:
            snap_policy = rng.choice(snapshot_pool) if (self_play and snapshot_pool) else None
            rl_alpha    = SELF_PLAY_ALPHA if (self_play and snapshot_pool) else 0.0
            opponents = scheduler.make_opponents(
                step=ep, game_seed=ep_seed,
                recent_winrate=last_eval_vs_random,
                rl_policy=snap_policy,
                rl_alpha=rl_alpha,
            )
        elif mixed:
            opponents = make_opponents(ep_seed, n_heuristic=0, mixed=True, mixed_rng=mixed_rng)
        else:
            opponents = make_opponents(ep_seed, n_heuristic=n_heuristic_override)

        eps = epsilon_schedule(ep, ramp_steps=eps_ramp_steps)
        won, rl_agent, _, _ = run_one_game(policy, seed=ep_seed, opponents=opponents, training=True, gamma=gamma, epsilon=eps)

        lp, vs, rw, ent, head_ents, ppo_data, ep_metrics = rl_agent.finish_episode(won)
        if no_shaping:
            rw = [0.0] * (len(rw) - 1) + rw[-1:]

        # Accumulate into the PPO batch
        batch_lp.extend(lp)
        batch_vs.extend(vs)
        batch_rw.extend(rw)
        batch_ent.extend(ent)
        batch_hents["vertex"].extend(head_ents.get("vertex", []))
        batch_hents["type"].extend(head_ents.get("type", []))
        batch_vertex_avg_masks.append(ep_metrics.get("vertex_avg_mask", 2.0))
        for k in batch_ppo:
            batch_ppo[k].extend(ppo_data.get(k, []))
        aggregator.record_episode(ep_metrics)

        # PPO update every BATCH_EPISODES episodes
        if ep % BATCH_EPISODES == 0:
            update_info = ppo_update(
                policy, optimizer,
                ppo_data      = batch_ppo,
                old_log_probs = batch_lp,
                old_values    = batch_vs,
                rewards       = batch_rw,
                gamma         = gamma,
                clip_eps      = clip_eps,
                ppo_epochs    = ppo_epochs,
                entropy_coef  = entropy_schedule(ep + entropy_start_ep),
            )
            aggregator.record_update(update_info)
            batch_lp, batch_vs, batch_rw, batch_ent = [], [], [], []
            batch_hents = {"vertex": [], "type": []}
            batch_ppo   = {k: [] for k in batch_ppo}
            batch_vertex_avg_masks = []

        # Progress line (show last update_info if available)
        elapsed = time.time() - t0
        rate    = ep / elapsed
        eta     = (num_episodes - ep) / rate if rate > 0 else 0
        curr_tag = f"  {scheduler.label(ep)}" if use_curriculum else ""
        loss_str = f"loss={update_info.get('loss', 0):+.3f}" if update_info else "accumulating..."
        print(
            f"\r  ep {ep:5d}/{num_episodes}  {'WIN' if won else 'loss'}  "
            f"[{opponent_label(opponents)}]{curr_tag}  "
            f"{loss_str}  {rate:.1f} g/s  ETA {eta/60:.0f}m",
            end="", flush=True,
        )

        if ep % eval_every == 0:
            print()

            # Primary benchmark: vs heuristic (drives best-checkpoint selection)
            h_metrics = evaluate_vs_heuristic(policy, n_games=500, seed_offset=ep)
            # Diagnostic: vs random (monitor baseline competence; fed to curriculum gate)
            r_metrics = evaluate_vs_random(policy, n_games=800, seed_offset=ep)
            last_eval_vs_random = r_metrics["win_rate"]

            curr_metrics = scheduler.get_metrics(ep) if use_curriculum else {"alpha": 1.0, "rolling_avg_heuristic": 0.0}
            alpha = curr_metrics["alpha"]
            avg_h = curr_metrics["rolling_avg_heuristic"]

            print(
                f"  [ep={ep}]  α={alpha:.3f}  H̄={avg_h:.2f}"
                f"  vs_heuristic={h_metrics['win_rate']:.2%}(vp={h_metrics['avg_vp']:.1f} top2={h_metrics['top2_rate']:.2%})"
                f"  vs_random={r_metrics['win_rate']:.2%}(vp={r_metrics['avg_vp']:.1f})"
                f"  entropy_coef={entropy_schedule(ep + entropy_start_ep):.4f}",
                flush=True,
            )

            if use_curriculum:
                dist = curr_metrics.get("h_distribution", {})
                print(f"  H-dist: {dist}", flush=True)

            # Policy diagnostics from the aggregated training window
            diag = aggregator.build_report()
            MetricsAggregator.print_report(diag)
            aggregator.reset()

            wr_llm = float("nan")
            if llm_model and llm_eval_every > 0 and ep % llm_eval_every == 0:
                print(f"  [ep={ep}] running LLM eval ({llm_model})…", flush=True)
                wr_llm = evaluate_vs_llm(policy, llm_model, n_games=20)
                print(f"  [ep={ep}] vs_llm={wr_llm:.2%}", flush=True)

            def _f(v, fmt=".4f"): return format(v, fmt) if isinstance(v, float) else ""

            csv_rows.append({
                "episode":                ep,
                "alpha":                  f"{alpha:.4f}",
                "rolling_avg_heuristic":  f"{avg_h:.3f}",
                # Primary eval
                "vs_heuristic_winrate":   _f(h_metrics["win_rate"]),
                "vs_heuristic_avg_vp":    _f(h_metrics["avg_vp"], ".3f"),
                "vs_heuristic_top2_rate": _f(h_metrics["top2_rate"]),
                "vs_heuristic_vp_std":    _f(h_metrics.get("vp_std", 0.0), ".3f"),
                "vs_heuristic_vp_min":    _f(h_metrics.get("vp_min", 0.0), ".1f"),
                "vs_heuristic_vp_median": _f(h_metrics.get("vp_median", 0.0), ".1f"),
                "vs_heuristic_vp_max":    _f(h_metrics.get("vp_max", 0.0), ".1f"),
                "vs_heuristic_avg_turns": _f(h_metrics.get("avg_turns", 0.0), ".1f"),
                # Random diagnostic
                "vs_random_winrate":      _f(r_metrics["win_rate"]),
                "vs_random_avg_vp":       _f(r_metrics["avg_vp"], ".3f"),
                # LLM eval
                "vs_llm_winrate":         _f(wr_llm) if not (wr_llm != wr_llm) else "",
                # Policy diagnostics — legacy normalised entropy
                "ent_type":               _f(diag.get("ent_type", 0.0), ".3f"),
                "ent_vertex":             _f(diag.get("ent_vertex", 0.0), ".3f"),
                "ent_edge":               _f(diag.get("ent_edge", 0.0), ".3f"),
                "vertex_ent_norm":        _f(diag.get("vertex_ent_norm", 0.0), ".3f"),
                "edge_ent_norm":          _f(diag.get("edge_ent_norm", 0.0), ".3f"),
                # Correctly normalised entropy (H / log(avg_legal))
                "type_ent_norm2":         _f(diag.get("type_ent_norm2", 0.0), ".3f"),
                "vertex_ent_norm2":       _f(diag.get("vertex_ent_norm2", 0.0), ".3f"),
                "edge_ent_norm2":         _f(diag.get("edge_ent_norm2", 0.0), ".3f"),
                "type_avg_mask":          _f(diag.get("type_avg_mask", 0.0), ".2f"),
                "vertex_avg_mask":        _f(diag.get("vertex_avg_mask", 0.0), ".2f"),
                "edge_avg_mask":          _f(diag.get("edge_avg_mask", 0.0), ".2f"),
                # Head utilisation
                "head_util_vertex":       _f(diag.get("head_util_vertex", 0.0), ".3f"),
                "head_util_edge":         _f(diag.get("head_util_edge", 0.0), ".3f"),
                "head_util_want":         _f(diag.get("head_util_want", 0.0), ".3f"),
                # Other diagnostics
                "vertex_collapse":        _f(diag.get("vertex_collapse", 0.0), ".2f"),
                "unique_vertex_ratio":    _f(diag.get("unique_vertex_ratio", 0.0), ".3f"),
                "unique_edge_ratio":      _f(diag.get("unique_edge_ratio", 0.0), ".3f"),
                "action_diversity":       _f(diag.get("action_diversity", 0.0), ".1f"),
                # Training signal
                "train_mean_advantage":   _f(diag.get("train_mean_advantage", 0.0), ".4f"),
                "train_actor_loss":       _f(diag.get("train_actor_loss", 0.0), ".4f"),
                "train_critic_loss":      _f(diag.get("train_critic_loss", 0.0), ".4f"),
                "train_entropy_bonus":    _f(diag.get("train_entropy_bonus", 0.0), ".4f"),
                "train_type_floor_loss":  _f(diag.get("train_type_floor_loss", 0.0), ".5f"),
                "train_vertex_floor_loss":_f(diag.get("train_vertex_floor_loss", 0.0), ".5f"),
                "train_kl_loss":          _f(diag.get("train_kl_loss", 0.0), ".5f"),
                "entropy_coef":           _f(entropy_schedule(ep + entropy_start_ep), ".5f"),
                "epsilon":                _f(epsilon_schedule(ep, ramp_steps=eps_ramp_steps), ".4f"),
            })
            CSV_FIELDS_FULL = list(csv_rows[0].keys())
            with open(log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS_FULL)
                w.writeheader()
                w.writerows(csv_rows)

            # Save checkpoint; update best using primary benchmark (vs heuristic)
            policy.save(os.path.join(checkpoint_dir, f"rl_episode_{ep}.pt"))
            if h_metrics["win_rate"] > best_win_rate:
                best_win_rate = h_metrics["win_rate"]
                policy.save(os.path.join(checkpoint_dir, "rl_best.pt"))
                print(f"  *** New best vs heuristic: {best_win_rate:.2%} → rl_best.pt ***")
            # Also track best vs_random — visible indicator of regression
            if r_metrics["win_rate"] > best_vs_random:
                best_vs_random = r_metrics["win_rate"]
                policy.save(os.path.join(checkpoint_dir, "rl_best_random.pt"))
                print(f"  *** New best vs random:    {best_vs_random:.2%} → rl_best_random.pt ***")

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
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--resume", metavar="PATH", default=None,
                   help="Resume training from a .pt checkpoint (e.g. checkpoints/rl_best_random.pt).")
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
    p.add_argument("--ramp-steps", type=int, default=80_000,
                   help="Episodes to ramp alpha from 0→1 (default 80,000).")
    p.add_argument("--cap-thresholds", type=int, nargs=3, metavar=("A", "B", "C"),
                   default=None,
                   help="Step thresholds for heuristic caps 1,2,3 (default: 0 10000 30000).")
    p.add_argument("--eps-ramp-steps", type=int, default=EPS_RAMP_STEPS,
                   help="Episodes to decay heuristic epsilon from 1.0→0.0 (default 25,000).")
    p.add_argument("--gnn", action="store_true",
                   help="Use GNN policy (GNNCatanPolicy) instead of flat MLP.")
    p.add_argument("--ppo-epochs", type=int, default=PPO_EPOCHS,
                   help=f"PPO gradient steps per collected batch (default {PPO_EPOCHS}).")
    p.add_argument("--clip-eps", type=float, default=CLIP_EPS,
                   help=f"PPO probability ratio clip bound (default {CLIP_EPS}).")
    p.add_argument("--bc-reference", metavar="PATH", default=None,
                   help="Frozen BC policy (.pt) to anchor RL via KL regularisation.")
    p.add_argument("--entropy-start-ep", type=int, default=0,
                   help="Offset entropy schedule so resumed policies don't restart at 0.05. "
                        "Set to ~10000 when resuming a trained checkpoint.")
    p.add_argument("--self-play", action="store_true",
                   help="Enable frozen-snapshot self-play opponents (saves snapshot every "
                        f"{SNAPSHOT_EVERY:,} episodes, pool size {SNAPSHOT_POOL_MAX}).")
    p.add_argument("--snapshot-anchor", metavar="PATH", default=None,
                   help="Path to a .pt checkpoint to keep permanently in the self-play "
                        "pool (never evicted). Use the best historical checkpoint.")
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
        resume=args.resume,
        seed=args.seed,
        no_shaping=args.no_shaping,
        n_heuristic_override=args.heuristic,
        mixed=args.mixed,
        ramp_steps=args.ramp_steps,
        cap_schedule=cap_schedule,
        eps_ramp_steps=args.eps_ramp_steps,
        bc_reference=args.bc_reference,
        use_gnn=args.gnn,
        entropy_start_ep=args.entropy_start_ep,
        self_play=args.self_play,
        snapshot_anchor=args.snapshot_anchor,
        ppo_epochs=args.ppo_epochs,
        clip_eps=args.clip_eps,
    )


if __name__ == "__main__":
    main()
