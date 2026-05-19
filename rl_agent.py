"""RLAgent — parameterized action architecture.

All target selection (vertex, edge, tile, victim, want-resource) is done by
dedicated neural parameter heads conditioned on the sampled action type.
No heuristic target selectors remain in the policy path.

Hard assertions are raised for any illegal action — no silent fallback.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch.distributions import Categorical

from board import Resource
from game import CatanGame, Phase, DevCard
from rl_policy import (
    CatanPolicy, PolicyMasks,
    ACTION_TYPES, N_ACTIONS, PARAM_TYPE, WANT_RESOURCES,
    TILE_POSITIONS, TILE_POS_INDEX,
    VERTEX_DIM, EDGE_DIM, TILE_DIM, VICTIM_DIM, WANT_DIM,
    extract_features, build_masks,
    _build_vertex_mask, _build_edge_mask, _build_tile_mask,
    _build_victim_mask, _build_want_mask,
    _opponent_block_value,
)
import math

# ── Reward shaping weights (tune here) ───────────────────────────────────────

_VP_WEIGHT:            float = 1.00   # per victory point gained
_PROD_WEIGHT:          float = 0.25   # per unit increase in expected production score (raised from 0.05)
_ROBBER_WEIGHT:        float = 0.10   # per unit decrease in robber blocking impact
_EXPAND_WEIGHT:        float = 0.05   # per unit increase in road count (normalised 0–1)

# Event-based bonuses — additive to the delta signals above.
# These improve credit assignment for discrete high-value actions.
_SETTLEMENT_BONUS:          float = 0.05   # per settlement placed (main game only)
_SETTLEMENT_QUALITY_WEIGHT: float = 0.02   # × quality_score ∈ [0, ~2]; rewards pip count + diversity
_CITY_BONUS:                float = 0.10   # per city placed (net upgrade)
_ROAD_BONUS:                float = 0.03   # per road built in main game
_LONGEST_ROAD_BONUS:        float = 0.03   # acquiring longest road (+2VP also fires VP signal)
_TRADE_BONUS:               float = 0.02   # any completed maritime trade
_OPP_BLOCK_WEIGHT:          float = 0.08   # per unit increase in opponent production blocked by robber


def _heuristic_best_vertex(valid_spots: List[int], game: "CatanGame") -> int:
    """Score each legal vertex by pip count + resource diversity; return best index.
    Mirrors HeuristicAgent._score_vertex_setup — used as spatial teacher for ε-greedy.
    """
    from rl_policy import _ROLL_PROB

    best_vid, best_score = valid_spots[0], -1.0
    for vid in valid_spots:
        v = game.board.vertices[vid]
        pips: int = 0
        resources: set = set()
        for (q, r) in v.adjacent_tiles:
            tile = game.board.tiles[(q, r)]
            if tile.resource is None or tile.resource == Resource.DESERT or tile.number is None:
                continue
            pips += _ROLL_PROB.get(tile.number, 0)
            resources.add(tile.resource)
        score = pips + 3.0 * len(resources)
        if score > best_score:
            best_score, best_vid = score, vid
    return best_vid


def _heuristic_best_edge(valid_edges: List[int], game: "CatanGame") -> int:
    """Pick the edge whose endpoints have the best unoccupied vertex score.
    Mirrors HeuristicAgent._best_edge_toward — used as spatial teacher for ε-greedy.
    """
    from rl_policy import _ROLL_PROB

    def _vscore(vid: int) -> float:
        v = game.board.vertices[vid]
        if v.building is not None:
            return -999.0
        pips: int = 0
        resources: set = set()
        for (q, r) in v.adjacent_tiles:
            tile = game.board.tiles[(q, r)]
            if tile.resource is None or tile.resource == Resource.DESERT or tile.number is None:
                continue
            pips += _ROLL_PROB.get(tile.number, 0)
            resources.add(tile.resource)
        return pips + 3.0 * len(resources)

    best_eid, best_score = valid_edges[0], -float("inf")
    for eid in valid_edges:
        edge = game.board.edges[eid]
        score = max(_vscore(edge.v1), _vscore(edge.v2))
        if score > best_score:
            best_score, best_eid = score, eid
    return best_eid


def _settlement_quality_score(game: "CatanGame", vertex_id: int) -> float:
    """Quality of a just-placed settlement vertex.

    pip_score   = sum of _ROLL_PROB values for adjacent non-desert tiles / 15
                  ∈ [0, 1]; max 15 = three tiles each with a 6 or 8
    diversity   = unique resource types adjacent / 3
                  ∈ [0, 1]; rewards accessing different resources

    Combined score ∈ [0, ~2].  Intentionally not normalised further so the
    weight keeps it small relative to the VP signal.
    """
    from rl_policy import _ROLL_PROB
    from board import Resource

    v = game.board.vertices[vertex_id]
    total_pips = 0
    resources: set = set()
    for (q, r) in v.adjacent_tiles:
        tile = game.board.tiles[(q, r)]
        if tile.resource is None or tile.resource == Resource.DESERT or tile.number is None:
            continue
        total_pips += _ROLL_PROB.get(tile.number, 0)
        resources.add(tile.resource)

    pip_score       = total_pips / 15.0    # 15 = three 6/8 tiles
    diversity_score = len(resources) / 3.0
    return pip_score + diversity_score


# ── Rollout metrics (per-episode, lightweight) ────────────────────────────────

class RolloutMetrics:
    """Accumulates per-step metrics during one training episode.

    All values are stored as plain Python floats/ints — no Tensor references
    kept, so there is zero impact on the computation graph or GC.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        # Per-head entropy lists (floats)
        self.ent_type:   List[float] = []
        self.ent_vertex: List[float] = []
        self.ent_edge:   List[float] = []
        self.ent_tile:   List[float] = []
        self.ent_victim: List[float] = []
        self.ent_want:   List[float] = []
        # Action type counts
        self.action_counts: List[int] = [0] * N_ACTIONS
        # Spatial samples (for collapse / diversity detection)
        self.vertex_samples: List[int] = []
        self.edge_samples:   List[int] = []
        self.tile_samples:   List[int] = []
        self.victim_samples: List[int] = []
        self.want_samples:   List[int] = []
        self.steps: int = 0
        # Mask size tracking for properly normalised entropy diagnostics
        self._type_mask_sizes:   List[float] = []
        self._vertex_mask_sizes: List[float] = []
        self._edge_mask_sizes:   List[float] = []

    def record(
        self,
        action: str,
        param_idx: Optional[int],
        param_key: Optional[str],
        type_ent: float,
        param_ent: float,
    ) -> None:
        """Record one ACTION-phase decision. Called inside _sample_action."""
        self.ent_type.append(type_ent)
        self.action_counts[ACTION_TYPES.index(action)] += 1
        self.steps += 1

        if param_key == "vertex" and param_idx is not None:
            self.ent_vertex.append(param_ent)
            self.vertex_samples.append(param_idx)
        elif param_key == "edge" and param_idx is not None:
            self.ent_edge.append(param_ent)
            self.edge_samples.append(param_idx)
        elif param_key == "tile" and param_idx is not None:
            self.ent_tile.append(param_ent)
            self.tile_samples.append(param_idx)
        elif param_key == "victim" and param_idx is not None:
            self.ent_victim.append(param_ent)
            self.victim_samples.append(param_idx)
        elif param_key == "want" and param_idx is not None:
            self.ent_want.append(param_ent)
            self.want_samples.append(param_idx)
        else:
            # No-param action — param_ent is 0.0 by convention
            pass

    def summarize(self) -> dict:
        """Compute episode-level summary. Called once at episode end."""

        def _mean(lst: list) -> float:
            return sum(lst) / len(lst) if lst else 0.0

        def _norm_entropy(samples: list, dim: int) -> Tuple[float, float]:
            """Normalised entropy and raw entropy from a list of sampled indices."""
            if not samples:
                return 0.0, 0.0
            counts: Dict[int, int] = {}
            for s in samples:
                counts[s] = counts.get(s, 0) + 1
            total = len(samples)
            raw_ent = -sum((c / total) * math.log(c / total + 1e-12)
                           for c in counts.values())
            max_ent = math.log(dim)
            return raw_ent, raw_ent / max_ent if max_ent > 0 else 0.0

        def _norm_ent2(ent_list: list, mask_sizes: list) -> float:
            """Entropy normalised by log(avg_mask_size): true exploration measure ∈ [0,1].
            Unlike legacy *_ent_norm, this accounts for how many actions were actually legal."""
            if not ent_list or not mask_sizes:
                return 0.0
            avg_ent  = sum(ent_list) / len(ent_list)
            avg_mask = sum(mask_sizes) / len(mask_sizes)
            max_ent  = math.log(max(avg_mask, 2.0))
            return avg_ent / max_ent if max_ent > 0 else 0.0

        v_ent_raw, v_ent_norm = _norm_entropy(self.vertex_samples, VERTEX_DIM)
        e_ent_raw, e_ent_norm = _norm_entropy(self.edge_samples,   EDGE_DIM)
        t_ent_raw, t_ent_norm = _norm_entropy(self.tile_samples,   TILE_DIM)

        n_v = max(len(self.vertex_samples), 1)
        n_e = max(len(self.edge_samples),   1)
        n_t = max(len(self.tile_samples),   1)

        return {
            # Per-head mean entropies
            "ent_type":   _mean(self.ent_type),
            "ent_vertex": _mean(self.ent_vertex),
            "ent_edge":   _mean(self.ent_edge),
            "ent_tile":   _mean(self.ent_tile),
            "ent_victim": _mean(self.ent_victim),
            "ent_want":   _mean(self.ent_want),
            # Legacy spatial entropy (normed against full dimension — kept for backwards compat)
            "vertex_ent_norm": v_ent_norm,
            "edge_ent_norm":   e_ent_norm,
            "tile_ent_norm":   t_ent_norm,
            # Correctly normalised entropy: H / log(avg_legal_actions) ∈ [0, 1]
            "type_ent_norm2":   _norm_ent2(self.ent_type,   self._type_mask_sizes),
            "vertex_ent_norm2": _norm_ent2(self.ent_vertex, self._vertex_mask_sizes),
            "edge_ent_norm2":   _norm_ent2(self.ent_edge,   self._edge_mask_sizes),
            # Average mask sizes per head (how many legal actions existed on average)
            "type_avg_mask":   _mean(self._type_mask_sizes),
            "vertex_avg_mask": _mean(self._vertex_mask_sizes),
            "edge_avg_mask":   _mean(self._edge_mask_sizes),
            # Head utilisation: fraction of ACTION steps each parameter head was invoked
            "head_util_vertex": len(self.vertex_samples) / max(self.steps, 1),
            "head_util_edge":   len(self.edge_samples)   / max(self.steps, 1),
            "head_util_want":   len(self.want_samples)   / max(self.steps, 1),
            # Collapse flag (1.0 = collapsed; uses legacy normed entropy)
            "vertex_collapse": float(v_ent_norm < 0.5 and len(self.vertex_samples) > 4),
            "edge_collapse":   float(e_ent_norm < 0.5 and len(self.edge_samples)   > 4),
            "tile_collapse":   float(t_ent_norm < 0.5 and len(self.tile_samples)   > 4),
            # Unique usage ratios
            "unique_vertex_ratio": len(set(self.vertex_samples)) / n_v,
            "unique_edge_ratio":   len(set(self.edge_samples))   / n_e,
            "unique_tile_ratio":   len(set(self.tile_samples))   / n_t,
            # Action type diversity
            "action_diversity": sum(1 for c in self.action_counts if c > 0),
            # Sample counts (useful for weighting aggregates)
            "n_vertex_samples": len(self.vertex_samples),
            "n_edge_samples":   len(self.edge_samples),
            "n_steps": self.steps,
        }


class RLAgent:
    """Actor-critic Catan player with parameterized action selection.
    Set training=False for greedy evaluation (argmax instead of sampling).
    """

    def __init__(
        self,
        pid: int,
        policy: CatanPolicy,
        training: bool = True,
        gamma: float = 0.99,
    ) -> None:
        self.pid      = pid
        self.policy   = policy
        self.training = training
        self.gamma    = gamma
        self.epsilon: float = 0.0   # heuristic spatial override probability (set by training loop)
        # Episode buffers — cleared after finish_episode()
        self._log_probs:       List[torch.Tensor] = []
        self._values:          List[torch.Tensor] = []
        self._rewards:         List[float]        = []
        self._entropies:       List[torch.Tensor] = []
        self._vertex_ents:     List[torch.Tensor] = []
        self._type_ents_grad:  List[torch.Tensor] = []
        self._states:          List[torch.Tensor] = []   # x_global per step (always stored)
        # ── PPO per-step data (needed for multi-epoch re-computation) ────────
        self._type_idxs:   List[int]                     = []
        self._param_idxs:  List[int]                     = []   # -1 for no-param
        self._param_keys:  List[Optional[str]]           = []   # "vertex"/"edge"/etc or None
        self._type_masks:  List[torch.Tensor]            = []   # (11,) bool
        self._param_masks: List[Optional[torch.Tensor]]  = []   # param-dim bool or None
        # GNN: per-step board features for re-computation
        self._gnn_tile_feats:   List[torch.Tensor]       = []   # (19,8) per step
        self._gnn_vertex_feats: List[torch.Tensor]       = []   # (54,16) per step
        # Cached from _do_forward_type — consumed per step
        self._last_gnn_tf: Optional[torch.Tensor]        = None
        self._last_gnn_vf: Optional[torch.Tensor]        = None
        # Reward shaping state — initialised to 0; updated by initialize_reward_state()
        self._last_vp:               float = 0.0
        self._last_prod:             float = 0.0
        self._last_robber:           float = 0.0
        self._last_expansion:        float = 0.0
        # Event-tracking for discrete bonuses
        self._last_num_settlements:  int   = 0
        self._last_num_cities:       int   = 0
        self._last_num_roads:        int   = 0
        self._last_has_longest_road: bool  = False
        self._last_opp_block:        float = 0.0   # opponent production blocked by robber
        self._pending_trade_bonus:   float = 0.0   # accumulated by _execute_action
        self._pending_quality_bonus: float = 0.0   # settlement quality, set by _execute_action
        # Lightweight per-episode metric accumulator (always active)
        self._rollout_metrics: RolloutMetrics = RolloutMetrics()

    # ── Public interface ──────────────────────────────────────────────────────

    def act(self, game: CatanGame) -> List[str]:
        phase = game.phase
        pid   = self.pid

        if phase == Phase.ROLL_FOR_ORDER:
            return self._auto_roll_for_order(game)

        if phase == Phase.ROLL:
            return self._auto_roll(game)

        active = game.active_player
        if phase not in (Phase.DISCARD,) and (active is None or active.pid != pid):
            return []

        if phase == Phase.SETUP_SETTLEMENT:
            return self._policy_setup_settlement(game)

        if phase == Phase.SETUP_ROAD:
            return self._policy_setup_road(game)

        if phase == Phase.DISCARD:
            if pid not in game._must_discard:
                return []
            return self._heuristic_discard(game)

        if phase == Phase.MOVE_ROBBER:
            return self._policy_move_robber(game)

        if phase == Phase.STEAL:
            return self._policy_steal(game)

        if phase == Phase.ACTION:
            return self._policy_action_loop(game)

        return []

    def initialize_reward_state(self, game: CatanGame) -> None:
        """Snapshot post-setup game state so the first ACTION-phase reward
        is delta from this baseline, not from the 0-initialised defaults."""
        from rl_policy import _expected_production, _robber_impact
        pid = self.pid
        self._last_vp               = float(game.players[pid].victory_points(game.board))
        self._last_prod             = sum(_expected_production(game, pid))
        self._last_robber           = _robber_impact(game, pid)
        self._last_expansion        = game.players[pid].num_roads / 15.0
        self._last_num_settlements  = game.players[pid].num_settlements
        self._last_num_cities       = game.players[pid].num_cities
        self._last_num_roads        = game.players[pid].num_roads
        self._last_has_longest_road = game.players[pid].has_longest_road
        self._last_opp_block        = _opponent_block_value(game, pid)
        self._pending_trade_bonus   = 0.0
        self._pending_quality_bonus = 0.0
        self._pending_quality_bonus = 0.0

    def record_step_reward(self, game: CatanGame) -> None:
        """Additive dense shaping after each ACTION turn (training only).

        Delta signals (continuous):
          ΔVP            × 1.00  — each victory point gained
          Δproduction    × 0.05  — increase in expected resource production
          Δrobber-relief × 0.10  — reduction in robber blocking fraction
          Δexpansion     × 0.05  — increase in road count (normalised)

        Event bonuses (discrete, per turn):
          Settlement built  +0.05
          City built        +0.10
          Longest road won  +0.03
          Trade completed   +0.02 per trade (accumulated by _execute_action)
        """
        from rl_policy import _expected_production, _robber_impact
        pid = self.pid

        current_vp          = float(game.players[pid].victory_points(game.board))
        current_prod        = sum(_expected_production(game, pid))
        current_robber      = _robber_impact(game, pid)
        current_expansion   = game.players[pid].num_roads / 15.0
        current_settlements = game.players[pid].num_settlements
        current_cities      = game.players[pid].num_cities
        current_roads       = game.players[pid].num_roads
        current_has_lr      = game.players[pid].has_longest_road

        shaping = (
            _VP_WEIGHT     * (current_vp       - self._last_vp)
            + _PROD_WEIGHT   * (current_prod     - self._last_prod)
            + _ROBBER_WEIGHT * (self._last_robber - current_robber)
            + _EXPAND_WEIGHT * (current_expansion - self._last_expansion)
        )

        # Event bonuses
        delta_s = current_settlements - self._last_num_settlements
        delta_c = current_cities      - self._last_num_cities
        delta_r = current_roads       - self._last_num_roads
        if delta_s > 0:
            shaping += _SETTLEMENT_BONUS * delta_s
        if delta_c > 0:
            shaping += _CITY_BONUS * delta_c
        if delta_r > 0:
            shaping += _ROAD_BONUS * delta_r
        if current_has_lr and not self._last_has_longest_road:
            shaping += _LONGEST_ROAD_BONUS
        shaping += self._pending_trade_bonus    # drained here after _execute_action set it
        shaping += self._pending_quality_bonus  # settlement quality bonus

        # Opponent-blocking reward: rewards placing/keeping robber on opponents' tiles
        current_opp_block = _opponent_block_value(game, pid)
        shaping += _OPP_BLOCK_WEIGHT * (current_opp_block - self._last_opp_block)

        if self._rewards:
            self._rewards[-1] += shaping

        self._last_vp               = current_vp
        self._last_prod             = current_prod
        self._last_robber           = current_robber
        self._last_expansion        = current_expansion
        self._last_num_settlements  = current_settlements
        self._last_num_cities       = current_cities
        self._last_num_roads        = current_roads
        self._last_has_longest_road = current_has_lr
        self._last_opp_block        = current_opp_block
        self._pending_trade_bonus   = 0.0
        self._pending_quality_bonus = 0.0

    def finish_episode(self, won: bool) -> Tuple[
        List[torch.Tensor], List[torch.Tensor], List[float],
        List[torch.Tensor], dict, List[torch.Tensor], dict,
    ]:
        """Append final reward, return all episode buffers + metrics, then clear.

        Returns:
            (log_probs, values, rewards, entropies, head_ents, states, episode_metrics_dict)

        head_ents: {"vertex": List[Tensor], "type": List[Tensor]} — for entropy floor losses
        states:    List[Tensor] of detached feature vectors — for KL regularisation loss
        """
        final = 1.0 if won else -0.1
        if self._rewards:
            self._rewards[-1] += final
        # else: no ACTION steps taken → nothing in any buffer; batch accumulator
        # will add nothing from this episode and the lengths stay consistent.
        out = (
            list(self._log_probs),
            list(self._values),
            list(self._rewards),
            list(self._entropies),
            {                                          # head entropy Tensors for floor losses
                "vertex": list(self._vertex_ents),
                "type":   list(self._type_ents_grad),
            },
            {                                          # PPO per-step data for multi-epoch updates
                "states":           list(self._states),
                "type_idxs":        list(self._type_idxs),
                "param_idxs":       list(self._param_idxs),
                "param_keys":       list(self._param_keys),
                "type_masks":       list(self._type_masks),
                "param_masks":      list(self._param_masks),
                "gnn_tile_feats":   list(self._gnn_tile_feats),
                "gnn_vertex_feats": list(self._gnn_vertex_feats),
            },
            self._rollout_metrics.summarize(),
        )
        self._log_probs.clear(); self._values.clear()
        self._rewards.clear();   self._entropies.clear()
        self._vertex_ents.clear(); self._type_ents_grad.clear()
        self._states.clear()
        self._type_idxs.clear();   self._param_idxs.clear()
        self._param_keys.clear();  self._type_masks.clear()
        self._param_masks.clear()
        self._gnn_tile_feats.clear(); self._gnn_vertex_feats.clear()
        self._last_gnn_tf = None;     self._last_gnn_vf = None
        self._rollout_metrics.reset()
        # Reset shaping state to 0-baseline (re-initialised by initialize_reward_state)
        self._last_vp               = 0.0
        self._last_prod             = 0.0
        self._last_robber           = 0.0
        self._last_expansion        = 0.0
        self._last_num_settlements  = 0
        self._last_num_cities       = 0
        self._last_num_roads        = 0
        self._last_has_longest_road = False
        self._last_opp_block        = 0.0
        self._pending_trade_bonus   = 0.0
        self._pending_quality_bonus = 0.0
        return out

    # ── Unified policy dispatch (MLP and GNN compatible) ─────────────────────

    def _is_gnn(self) -> bool:
        from rl_gnn import GNNCatanPolicy
        return isinstance(self.policy, GNNCatanPolicy)

    def _do_forward_type(self, x: torch.Tensor, game: "CatanGame"):
        """Returns (type_logits, value, h, v_emb_or_None, tile_feats_or_None)."""
        if self._is_gnn():
            from rl_gnn import extract_graph_features, get_topology
            topo = get_topology()
            tf, vf = extract_graph_features(game, self.pid)
            # Cache for PPO per-step storage (consumed in _policy_action_loop)
            self._last_gnn_tf = tf.detach()
            self._last_gnn_vf = vf.detach()
            return self.policy.forward_type(x, tf, vf, topo)   # 5-tuple
        result = self.policy.forward_type(x)                    # 3-tuple
        return (*result, None, None)

    def _do_forward_param(self, h, v_emb, tile_f, type_idx: int, game: "CatanGame"):
        """Returns param logits or None, dispatching to MLP or GNN."""
        if self._is_gnn():
            from rl_gnn import get_topology
            return self.policy.forward_param(h, v_emb, tile_f, type_idx, get_topology())
        return self.policy.forward_param(h, type_idx)

    def _do_forward_param_direct(self, h, v_emb, tile_f,
                                  conditioning_action: str, head_name: str,
                                  game: "CatanGame"):
        """forward_param_direct dispatching to MLP or GNN."""
        if self._is_gnn():
            from rl_gnn import get_topology
            return self.policy.forward_param_direct(
                h, v_emb, tile_f, conditioning_action, head_name, get_topology()
            )
        return self.policy.forward_param_direct(h, conditioning_action, head_name)

    # ── Auto phases (no choice) ───────────────────────────────────────────────

    def _auto_roll_for_order(self, game: CatanGame) -> List[str]:
        if self.pid not in game._order_pending:
            return []
        r = game.roll_for_order(self.pid)
        return [f"P{self.pid} rolled {r.data['total']} for order"] if r.ok else []

    def _auto_roll(self, game: CatanGame) -> List[str]:
        if not (game.active_player and game.active_player.pid == self.pid):
            return []
        r = game.roll_dice(self.pid)
        return [f"P{self.pid} rolled {r.data['total']}"] if r.ok else []

    # ── Heuristic discard (kept — combinatorial, not yet parameterized) ───────

    def _heuristic_discard(self, game: CatanGame) -> List[str]:
        count = game._must_discard[self.pid]
        hand  = game.players[self.pid].hand
        pool  = sorted([(r, c) for r, c in hand.items() if c > 0], key=lambda x: -x[1])
        result: Dict[Resource, int] = {}
        remaining = count
        for r, c in pool:
            take = min(c, remaining)
            if take:
                result[r] = take
                remaining -= take
            if remaining == 0:
                break
        res = game.discard(self.pid, result)
        assert res.ok, f"Discard rejected: {res.reason}"
        return [f"P{self.pid} discarded {count}"]

    # ── Policy-driven non-ACTION phases ───────────────────────────────────────

    def _policy_setup_settlement(self, game: CatanGame) -> List[str]:
        spots = game.get_valid_actions(self.pid).get("place_initial_settlement", [])
        assert spots, "SETUP_SETTLEMENT with no valid spots"

        # Heuristic guides setup when epsilon is still high (> 0.5 = first half of ramp).
        # Setup actions don't enter the RL buffer so there is no gradient to train this path;
        # using the heuristic ensures the agent starts each game from a good resource position.
        if self.training and self.epsilon > 0.5:
            vid = _heuristic_best_vertex(spots, game)
        else:
            mask = _build_vertex_mask(spots)
            assert mask.any()
            x = extract_features(game, self.pid)
            _, _, h, v_emb, tile_f = self._do_forward_type(x, game)
            logits = self._do_forward_param_direct(h, v_emb, tile_f, "build_settlement", "vertex", game)
            vid = self._sample_param(logits, mask, "vertex")

        r = game.place_initial_settlement(self.pid, vid)
        assert r.ok, f"place_initial_settlement at V{vid} rejected: {r.reason}"
        return [f"P{self.pid} placed settlement at V{vid}"]

    def _policy_setup_road(self, game: CatanGame) -> List[str]:
        edges = game.get_valid_actions(self.pid).get("place_initial_road", [])
        assert edges, "SETUP_ROAD with no valid edges"

        if self.training and self.epsilon > 0.5:
            eid = _heuristic_best_edge(edges, game)
        else:
            mask = _build_edge_mask(edges)
            assert mask.any()
            x = extract_features(game, self.pid)
            _, _, h, v_emb, tile_f = self._do_forward_type(x, game)
            logits = self._do_forward_param_direct(h, v_emb, tile_f, "build_road", "edge", game)
            eid = self._sample_param(logits, mask, "edge")

        r = game.place_initial_road(self.pid, eid)
        assert r.ok, f"place_initial_road at E{eid} rejected: {r.reason}"
        return [f"P{self.pid} placed road at E{eid}"]

    def _policy_move_robber(self, game: CatanGame) -> List[str]:
        mask = _build_tile_mask(game)
        assert mask.any(), "All tiles masked — impossible"

        x = extract_features(game, self.pid)
        _, _, h, v_emb, tile_f = self._do_forward_type(x, game)
        logits = self._do_forward_param_direct(h, v_emb, tile_f, "play_knight", "tile", game)
        tile_idx = self._sample_param(logits, mask, "tile")
        q, r = TILE_POSITIONS[tile_idx]

        result = game.move_robber(self.pid, q, r)
        assert result.ok, f"move_robber to ({q},{r}) rejected: {result.reason}"
        return [f"P{self.pid} moved robber to ({q},{r})"]

    def _policy_steal(self, game: CatanGame) -> List[str]:
        if not game._steal_targets:
            game.skip_steal(self.pid)
            return [f"P{self.pid} skipped steal (no targets)"]

        mask = _build_victim_mask(game, self.pid)
        assert game._steal_targets, "STEAL phase with empty _steal_targets — call skip_steal"
        assert mask.any(), "Victim mask is all-False; this is a bug"

        x = extract_features(game, self.pid)
        _, _, h, v_emb, tile_f = self._do_forward_type(x, game)
        logits = self._do_forward_param_direct(h, v_emb, tile_f, "play_knight", "victim", game)
        victim_pid = self._sample_param(logits, mask, "victim")

        result = game.steal(self.pid, victim_pid)
        assert result.ok, f"steal from P{victim_pid} rejected: {result.reason}"
        return [f"P{self.pid} stole from P{victim_pid}"]

    # ── Policy-driven ACTION phase ────────────────────────────────────────────

    def _policy_action_loop(self, game: CatanGame) -> List[str]:
        events: List[str] = []
        for _ in range(12):
            if game.phase != Phase.ACTION:
                break
            valid = game.get_valid_actions(self.pid)
            masks = build_masks(valid, game, self.pid)

            assert masks.type_mask.any(), "All action types masked — degenerate board state"

            # Auto-end if only end_turn is available
            meaningful = masks.type_mask.clone()
            meaningful[0] = False
            if not meaningful.any():
                r = game.end_turn(self.pid)
                assert r.ok, f"end_turn rejected: {r.reason}"
                break

            x = extract_features(game, self.pid)
            action, param_idx, joint_lp, type_ent, param_ent, type_idx, param_mask = \
                self._sample_action(x, masks, valid, game)

            if self.training:
                self._log_probs.append(joint_lp)
                self._values.append(self._last_value)
                self._rewards.append(0.0)
                self._entropies.append(type_ent + param_ent)
                # PPO per-step storage (needed for multi-epoch re-computation)
                self._states.append(x.detach())
                self._type_idxs.append(type_idx)
                self._param_idxs.append(param_idx if param_idx is not None else -1)
                self._param_keys.append(PARAM_TYPE.get(action))
                self._type_masks.append(masks.type_mask.detach())
                self._param_masks.append(param_mask.detach() if param_mask is not None else None)
                if self._is_gnn() and self._last_gnn_tf is not None:
                    self._gnn_tile_feats.append(self._last_gnn_tf)
                    self._gnn_vertex_feats.append(self._last_gnn_vf)

            event = self._execute_action(game, action, param_idx, valid)
            if event:
                events.append(event)

            if game.phase != Phase.ACTION:
                break

        if game.phase == Phase.ACTION:
            r = game.end_turn(self.pid)
            assert r.ok, f"end_turn rejected: {r.reason}"
        return events

    # ── Core sampling ─────────────────────────────────────────────────────────

    def _sample_action(
        self,
        x: torch.Tensor,
        masks: PolicyMasks,
        valid: dict,
        game: Optional["CatanGame"] = None,
    ) -> Tuple[str, Optional[int], torch.Tensor, torch.Tensor, torch.Tensor, int, Optional[torch.Tensor]]:
        """Two-phase sampling.
        Returns (action, param_idx, joint_lp, type_ent, param_ent, type_idx, param_mask).
        type_idx and param_mask are needed for PPO multi-epoch log-prob re-computation.
        """
        ctx = torch.no_grad() if not self.training else torch.enable_grad()
        with ctx:
            type_logits, value, h, _v_emb, _tile_f = self._do_forward_type(x, game)
        self._last_value = value
        # Cache GNN embeddings for Phase 2 (None for MLP)
        _gnn_v_emb, _gnn_tile_f = _v_emb, _tile_f

        # Phase 1 — action type
        type_logits_masked = type_logits.masked_fill(~masks.type_mask, float("-inf"))
        type_dist = Categorical(logits=type_logits_masked)
        type_idx  = type_dist.sample() if self.training else type_logits_masked.argmax()
        type_lp   = type_dist.log_prob(type_idx)
        type_ent  = type_dist.entropy()
        action    = ACTION_TYPES[type_idx.item()]

        # Track type mask size and entropy for correctly normalised diagnostics
        self._rollout_metrics._type_mask_sizes.append(float(masks.type_mask.sum()))
        # Keep type entropy Tensor for type-head floor loss
        if self.training:
            self._type_ents_grad.append(type_ent)

        # Phase 2 — parameter (conditioned on action type)
        with torch.no_grad() if not self.training else torch.enable_grad():
            param_logits = self._do_forward_param(h, _gnn_v_emb, _gnn_tile_f, type_idx.item(), game)

        if param_logits is None:
            # No-param action: record with 0.0 param entropy
            self._rollout_metrics.record(action, None, None, type_ent.item(), 0.0)
            return action, None, type_lp, type_ent, torch.tensor(0.0), type_idx.item(), None

        param_key  = PARAM_TYPE[action]   # moved up: needed for mask-size recording
        param_mask = self._select_param_mask(masks, action, valid)
        # Record param mask size for correctly normalised entropy (before assertion)
        if param_key == "vertex":
            self._rollout_metrics._vertex_mask_sizes.append(float(param_mask.sum()))
        elif param_key == "edge":
            self._rollout_metrics._edge_mask_sizes.append(float(param_mask.sum()))
        assert param_mask.any(), (
            f"Parameter mask for '{action}' (key={param_key}) is all-False. "
            f"Action was enabled in type_mask but no valid targets exist."
        )

        param_logits_masked = param_logits.masked_fill(~param_mask, float("-inf"))
        param_dist  = Categorical(logits=param_logits_masked)

        # ε-Greedy spatial override: heuristic picks vertex/edge, policy's log_prob used.
        # This bootstraps spatial learning — the REINFORCE gradient still trains the policy
        # toward heuristic-quality choices that led to wins.
        if (self.training and self.epsilon > 0.0
                and game is not None and param_key in ("vertex", "edge")):
            import random as _rng
            if _rng.random() < self.epsilon:
                legal = param_mask.nonzero(as_tuple=True)[0].tolist()
                forced = (_heuristic_best_vertex(legal, game) if param_key == "vertex"
                          else _heuristic_best_edge(legal, game))
                param_idx = torch.tensor(forced)
            else:
                param_idx = param_dist.sample()
        else:
            param_idx = param_dist.sample() if self.training else param_logits_masked.argmax()

        param_lp    = param_dist.log_prob(param_idx)
        param_ent   = param_dist.entropy()

        # Record per-head entropy and sampled index (floats only, no Tensor refs held)
        self._rollout_metrics.record(
            action, param_idx.item(), param_key,
            type_ent.item(), param_ent.item(),
        )
        # Vertex entropy floor: keep the Tensor with graph so the auxiliary loss
        # in reinforce_update can backpropagate through the vertex head.
        if param_key == "vertex" and self.training:
            self._vertex_ents.append(param_ent)
        return action, param_idx.item(), type_lp + param_lp, type_ent, param_ent, type_idx.item(), param_mask

    def _sample_param(self, logits: torch.Tensor, mask: torch.BoolTensor, label: str) -> int:
        """Sample (or argmax) from a single masked parameter distribution."""
        assert mask.any(), f"{label} parameter mask is all-False — bug in mask construction"
        masked = logits.masked_fill(~mask, float("-inf"))
        dist   = Categorical(logits=masked)
        idx    = dist.sample() if self.training else masked.argmax()
        return idx.item()

    @staticmethod
    def _select_param_mask(
        masks: PolicyMasks, action: str, valid: dict
    ) -> torch.BoolTensor:
        """Return the correctly scoped mask for the sampled action type.

        Vertex mask is scoped differently for build_settlement vs upgrade_city.
        Want mask is scoped to exclude the give-resource for each trade action.
        """
        if action == "build_settlement":
            return _build_vertex_mask(valid.get("settlement_spots", []))
        if action == "upgrade_city":
            return _build_vertex_mask(valid.get("city_spots", []))
        if action == "build_road":
            return masks.edge_mask
        if action.startswith("trade_"):
            give_res = Resource[action[len("trade_"):].upper()]
            return _build_want_mask(give_res)
        raise ValueError(f"_select_param_mask called for no-param action: {action}")

    # ── Execution (hard assertions, no silent fallback) ───────────────────────

    def _execute_action(
        self, game: CatanGame, action: str, param_idx: Optional[int], valid: dict
    ) -> Optional[str]:
        pid = self.pid

        if action == "end_turn":
            r = game.end_turn(pid)
            assert r.ok, f"end_turn rejected: {r.reason}"
            return None

        if action == "play_knight":
            r = game.play_dev_card(pid, DevCard.KNIGHT)
            assert r.ok, f"play_knight rejected: {r.reason}"
            return f"P{pid} played Knight"

        if action == "buy_dev_card":
            r = game.buy_dev_card(pid)
            assert r.ok, f"buy_dev_card rejected: {r.reason}"
            return f"P{pid} bought dev card ({r.data['card']})"

        if action == "upgrade_city":
            assert param_idx is not None
            r = game.upgrade_to_city(pid, param_idx)
            assert r.ok, f"upgrade_city at V{param_idx} rejected: {r.reason}"
            vp = game.players[pid].victory_points(game.board)
            return f"P{pid} upgraded city at V{param_idx} → {vp} VP"

        if action == "build_settlement":
            assert param_idx is not None
            r = game.build_settlement(pid, param_idx)
            assert r.ok, f"build_settlement at V{param_idx} rejected: {r.reason}"
            if self.training:
                quality = _settlement_quality_score(game, param_idx)
                self._pending_quality_bonus += _SETTLEMENT_QUALITY_WEIGHT * quality
            vp = game.players[pid].victory_points(game.board)
            return f"P{pid} built settlement at V{param_idx} → {vp} VP"

        if action == "build_road":
            assert param_idx is not None
            r = game.build_road(pid, param_idx)
            assert r.ok, f"build_road at E{param_idx} rejected: {r.reason}"
            return f"P{pid} built road at E{param_idx}"

        if action.startswith("trade_"):
            assert param_idx is not None
            give_res = Resource[action[len("trade_"):].upper()]
            want_res = WANT_RESOURCES[param_idx]
            assert give_res != want_res, (
                f"Self-trade detected: give={give_res} == want={want_res}. want_mask bug."
            )
            ratio = valid["trade_options"][action[len("trade_"):].upper()]
            r = game.maritime_trade(pid, give_res, ratio, want_res)
            assert r.ok, f"maritime_trade ({give_res}→{want_res}) rejected: {r.reason}"
            if self.training:
                self._pending_trade_bonus += _TRADE_BONUS
            return f"P{pid} traded {ratio}×{give_res.value} → {want_res.value}"

        raise ValueError(f"Unknown action in _execute_action: '{action}'")
