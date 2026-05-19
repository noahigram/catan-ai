"""Neural network policy and feature extraction for the RL Catan agent.

Architecture: two-phase forward pass.
  Phase 1: backbone → type logits + critic value + hidden state h
  Phase 2: cat([h, action_embedding(type_idx)]) → parameter logits
           (conditioned on the sampled action type)

Joint log probability:  log P(type, param | state) = log P(type | s) + log P(param | type, s)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from board import Resource
from game import CatanGame, Phase

# ── Action type vocabulary ────────────────────────────────────────────────────

ACTION_TYPES: List[str] = [
    "end_turn",          # 0
    "buy_dev_card",      # 1
    "upgrade_city",      # 2
    "build_settlement",  # 3
    "build_road",        # 4
    "trade_wood",        # 5
    "trade_brick",       # 6
    "trade_sheep",       # 7
    "trade_wheat",       # 8
    "trade_ore",         # 9
    "play_knight",       # 10
]
N_ACTIONS = len(ACTION_TYPES)

# ── Parameter head dimensions ─────────────────────────────────────────────────

VERTEX_DIM = 54
EDGE_DIM   = 72
TILE_DIM   = 19
VICTIM_DIM = 4   # one slot per player pid 0–3; self is always masked
WANT_DIM   = 5   # [WOOD, BRICK, SHEEP, WHEAT, ORE]

WANT_RESOURCES: List[Resource] = [
    Resource.WOOD, Resource.BRICK, Resource.SHEEP, Resource.WHEAT, Resource.ORE,
]

# Canonical (q, r) → tile index 0–18
TILE_POSITIONS: List[Tuple[int, int]] = [
    (q, r)
    for q in range(-2, 3)
    for r in range(max(-2, -q - 2), min(2, -q + 2) + 1)
]
TILE_POS_INDEX: Dict[Tuple[int, int], int] = {
    pos: i for i, pos in enumerate(TILE_POSITIONS)
}

# Which parameter head each ACTION phase action type requires
PARAM_TYPE: Dict[str, Optional[str]] = {
    "end_turn":         None,
    "buy_dev_card":     None,
    "play_knight":      None,
    "upgrade_city":     "vertex",
    "build_settlement": "vertex",
    "build_road":       "edge",
    "trade_wood":       "want",
    "trade_brick":      "want",
    "trade_sheep":      "want",
    "trade_wheat":      "want",
    "trade_ore":        "want",
}

# ── Roll probability table ────────────────────────────────────────────────────

_ROLL_PROB = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}

# ── Feature extraction ────────────────────────────────────────────────────────

def _expected_production(game: CatanGame, pid: int) -> List[float]:
    totals = {r: 0.0 for r in Resource if r != Resource.DESERT}
    for vid, v in game.board.vertices.items():
        if v.player != pid or v.building is None:
            continue
        mult = 2.0 if v.building == "city" else 1.0
        for (q, r) in v.adjacent_tiles:
            tile = game.board.tiles[(q, r)]
            if tile.resource == Resource.DESERT or tile.has_robber or tile.number is None:
                continue
            totals[tile.resource] += _ROLL_PROB.get(tile.number, 0) / 36.0 * mult
    cap = 0.70
    return [min(totals[r] / cap, 1.0) for r in (
        Resource.WOOD, Resource.BRICK, Resource.SHEEP, Resource.WHEAT, Resource.ORE
    )]


def _port_access(game: CatanGame, pid: int) -> List[float]:
    from board import PortType
    has = {pt: 0.0 for pt in PortType}
    for port in game.board.ports:
        for vid in (port.v1, port.v2):
            v = game.board.vertices[vid]
            if v.player == pid and v.building is not None:
                has[port.port_type] = 1.0
    return [
        has[PortType.GENERIC],
        has[PortType.WOOD], has[PortType.BRICK], has[PortType.SHEEP],
        has[PortType.WHEAT], has[PortType.ORE],
    ]


def _robber_impact(game: CatanGame, pid: int) -> float:
    if game.board.robber_tile is None:
        return 0.0
    q, r = game.board.robber_tile
    blocked = total = 0.0
    for vid, v in game.board.vertices.items():
        if v.player != pid or v.building is None:
            continue
        mult = 2.0 if v.building == "city" else 1.0
        for (tq, tr) in v.adjacent_tiles:
            tile = game.board.tiles[(tq, tr)]
            if tile.resource == Resource.DESERT or tile.number is None:
                continue
            prob = _ROLL_PROB.get(tile.number, 0) / 36.0 * mult
            total += prob
            if (tq, tr) == (q, r):
                blocked += prob
    return blocked / total if total > 0 else 0.0


def _opponent_block_value(game: CatanGame, pid: int) -> float:
    """Expected production per roll blocked from opponents by the current robber position.

    Returns an absolute value (not normalised) so the reward delta is proportional
    to how much stronger the block became or weakened.
    """
    if game.board.robber_tile is None:
        return 0.0
    rq, rr = game.board.robber_tile
    blocked = 0.0
    for vid, v in game.board.vertices.items():
        if v.player is None or v.player == pid or v.building is None:
            continue
        mult = 2.0 if v.building == "city" else 1.0
        for (tq, tr) in v.adjacent_tiles:
            if (tq, tr) != (rq, rr):
                continue
            tile = game.board.tiles[(tq, tr)]
            if tile.resource == Resource.DESERT or tile.number is None:
                continue
            blocked += _ROLL_PROB.get(tile.number, 0) / 36.0 * mult
    return blocked


def extract_features(game: CatanGame, pid: int) -> torch.Tensor:
    me = game.players[pid]
    others = sorted(
        [p for p in game.players if p.pid != pid],
        key=lambda p: -p.victory_points(game.board),
    )
    my_vp = me.victory_points(game.board)
    max_opp_vp = max(p.victory_points(game.board) for p in others) if others else 0

    feats = [
        min(me.hand.get(Resource.WOOD,  0), 10) / 10,
        min(me.hand.get(Resource.BRICK, 0), 10) / 10,
        min(me.hand.get(Resource.SHEEP, 0), 10) / 10,
        min(me.hand.get(Resource.WHEAT, 0), 10) / 10,
        min(me.hand.get(Resource.ORE,   0), 10) / 10,
        my_vp / 10,
        me.num_settlements / 5,
        me.num_cities / 4,
        me.num_roads / 15,
        min(len(me.dev_cards), 5) / 5,
        *_expected_production(game, pid),
        *_port_access(game, pid),
        _robber_impact(game, pid),
        others[0].victory_points(game.board) / 10, min(others[0].resource_count(), 15) / 15,
        others[1].victory_points(game.board) / 10, min(others[1].resource_count(), 15) / 15,
        others[2].victory_points(game.board) / 10, min(others[2].resource_count(), 15) / 15,
        min(game._turn_index or 0, 300) / 300,
        len(game._dev_deck) / 25,
        1.0 if game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD) else 0.0,
        max(0, max_opp_vp - my_vp) / 10,
        float(me.has_longest_road),
        float(me.has_largest_army),
        game._longest_road_for_player(pid) / 15,
        min(me.knights_played, 14) / 14,
        # ── Strategic position features (added) ──────────────────────────────
        # Signed VP gap: positive = I'm leading, negative = I'm behind.
        # The existing feature only encodes the deficit; this adds the lead signal.
        (my_vp - max_opp_vp) / 10,
        # Hand diversity: fraction of the 5 resource types present in hand.
        # High diversity = more building options; useful for trade decisions.
        len([r for r, c in me.hand.items() if c > 0 and r != Resource.DESERT]) / 5,
        # Total hand size normalised: tells the policy how much it has to spend.
        min(sum(me.hand.values()), 15) / 15,
    ]
    return torch.tensor(feats, dtype=torch.float32)


FEATURE_DIM = 39

# ── Mask dataclass ────────────────────────────────────────────────────────────

@dataclass
class PolicyMasks:
    type_mask:   torch.BoolTensor   # (11,)
    vertex_mask: torch.BoolTensor   # (54,)
    edge_mask:   torch.BoolTensor   # (72,)
    tile_mask:   torch.BoolTensor   # (19,)
    victim_mask: torch.BoolTensor   # (4,)
    want_mask:   torch.BoolTensor   # (5,)


# ── Mask builders ─────────────────────────────────────────────────────────────

def _build_type_mask(valid: dict, game: CatanGame, pid: int) -> torch.BoolTensor:
    p = game.players[pid]
    trade = valid.get("trade_options", {})
    mask = [
        True,
        bool(valid.get("can_buy_dev_card")),
        bool(valid.get("city_spots")),
        bool(valid.get("settlement_spots")),
        bool(valid.get("road_spots")),
        p.hand.get(Resource.WOOD,  0) >= trade.get("WOOD",  5),
        p.hand.get(Resource.BRICK, 0) >= trade.get("BRICK", 5),
        p.hand.get(Resource.SHEEP, 0) >= trade.get("SHEEP", 5),
        p.hand.get(Resource.WHEAT, 0) >= trade.get("WHEAT", 5),
        p.hand.get(Resource.ORE,   0) >= trade.get("ORE",   5),
        "knight" in valid.get("playable_dev_cards", []),
    ]
    return torch.tensor(mask, dtype=torch.bool)


def _build_vertex_mask(vids: List[int]) -> torch.BoolTensor:
    mask = torch.zeros(VERTEX_DIM, dtype=torch.bool)
    for v in vids:
        assert 0 <= v < VERTEX_DIM, f"Vertex ID {v} out of range [0, {VERTEX_DIM})"
        mask[v] = True
    return mask


def _build_edge_mask(eids: List[int]) -> torch.BoolTensor:
    mask = torch.zeros(EDGE_DIM, dtype=torch.bool)
    for e in eids:
        assert 0 <= e < EDGE_DIM, f"Edge ID {e} out of range [0, {EDGE_DIM})"
        mask[e] = True
    return mask


def _build_tile_mask(game: CatanGame) -> torch.BoolTensor:
    mask = torch.ones(TILE_DIM, dtype=torch.bool)
    if game.board.robber_tile is not None:
        idx = TILE_POS_INDEX.get(game.board.robber_tile)
        if idx is not None:
            mask[idx] = False
    assert mask.any(), "All tiles masked for robber — impossible with 19 tiles"
    return mask


def _build_victim_mask(game: CatanGame, pid: int) -> torch.BoolTensor:
    mask = torch.zeros(VICTIM_DIM, dtype=torch.bool)
    for target in game._steal_targets:
        assert target != pid, f"Steal targets must never include self (pid={pid})"
        assert 0 <= target < VICTIM_DIM, f"Target pid {target} out of range"
        mask[target] = True
    return mask


def _build_want_mask(give_res: Resource) -> torch.BoolTensor:
    """All resources valid except the one being given (no self-trade)."""
    mask = torch.ones(WANT_DIM, dtype=torch.bool)
    if give_res in WANT_RESOURCES:
        mask[WANT_RESOURCES.index(give_res)] = False
    return mask


def build_masks(valid: dict, game: CatanGame, pid: int) -> PolicyMasks:
    """Build all masks from the current game state and valid actions."""
    type_mask = _build_type_mask(valid, game, pid)

    # Vertex mask: union of all vertex-parameterised action targets (used contextually)
    all_verts = list(set(
        valid.get("settlement_spots", []) + valid.get("city_spots", [])
    ))
    vertex_mask = _build_vertex_mask(all_verts)

    edge_mask = _build_edge_mask(valid.get("road_spots", []))
    tile_mask  = _build_tile_mask(game)

    # Victim mask only meaningful in STEAL phase; safe to compute here anyway
    victim_mask = _build_victim_mask(game, pid)

    # Want mask: default all-True; refined per trade action at sampling time
    want_mask = torch.ones(WANT_DIM, dtype=torch.bool)

    return PolicyMasks(
        type_mask=type_mask,
        vertex_mask=vertex_mask,
        edge_mask=edge_mask,
        tile_mask=tile_mask,
        victim_mask=victim_mask,
        want_mask=want_mask,
    )


# ── Neural network ────────────────────────────────────────────────────────────

class CatanPolicy(nn.Module):
    EMB_DIM: int = 16   # action-type embedding dimension

    def __init__(self, input_dim: int = FEATURE_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Phase 1 heads
        self.type_head   = nn.Linear(hidden, N_ACTIONS)
        self.critic_head = nn.Linear(hidden, 1)
        # Action-type conditioning embedding
        self.action_embedding = nn.Embedding(N_ACTIONS, self.EMB_DIM)
        # Phase 2 heads: conditioned on cat([h, type_emb])
        param_in = hidden + self.EMB_DIM
        self.vertex_head = nn.Linear(param_in, VERTEX_DIM)
        self.edge_head   = nn.Linear(param_in, EDGE_DIM)
        self.tile_head   = nn.Linear(param_in, TILE_DIM)
        self.victim_head = nn.Linear(param_in, VICTIM_DIM)
        self.want_head   = nn.Linear(param_in, WANT_DIM)

    def forward_type(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Phase 1: backbone + type logits + critic value.

        Returns (type_logits (N_ACTIONS,), value (), h (hidden,)).
        Masking is the caller's responsibility.
        """
        h = self.backbone(x)
        return self.type_head(h), self.critic_head(h).squeeze(-1), h

    def encode_batch(
        self, x_batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, None, None]:
        """Batched Phase 1 for PPO re-computation. Returns (h, values, None, None)."""
        h = self.backbone(x_batch)
        return h, self.critic_head(h).squeeze(-1), None, None

    def forward_param(
        self, h: torch.Tensor, type_idx: int
    ) -> Optional[torch.Tensor]:
        """Phase 2: parameter logits conditioned on the selected action type.

        Returns raw logits (caller applies mask) or None for no-param actions.
        """
        param_key = PARAM_TYPE.get(ACTION_TYPES[type_idx])
        if param_key is None:
            return None
        type_emb    = self.action_embedding(torch.tensor(type_idx))
        param_input = torch.cat([h, type_emb], dim=-1)
        return getattr(self, f"{param_key}_head")(param_input)

    def forward_param_direct(
        self, h: torch.Tensor, conditioning_action: str, head_name: str
    ) -> torch.Tensor:
        """Forward param head for non-ACTION phases (robber, steal, setup).

        Allows conditioning on a semantically appropriate action type
        even when not in the ACTION phase.
        """
        type_idx    = ACTION_TYPES.index(conditioning_action)
        type_emb    = self.action_embedding(torch.tensor(type_idx))
        param_input = torch.cat([h, type_emb], dim=-1)
        return getattr(self, f"{head_name}_head")(param_input)

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "CatanPolicy":
        policy = cls(**kwargs)
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        policy.eval()
        return policy


# ── Debug logger ──────────────────────────────────────────────────────────────

from collections import defaultdict


def _distribution_entropy(counts: torch.Tensor) -> torch.Tensor:
    p = counts / counts.sum().clamp(min=1e-9)
    return -(p * p.clamp(min=1e-9).log()).sum()


class PolicyDebugLogger:
    """Lightweight counter-based logger for inspecting learned spatial distributions."""

    def __init__(self) -> None:
        self.action_counts = torch.zeros(N_ACTIONS)
        self.vertex_counts = torch.zeros(VERTEX_DIM)
        self.edge_counts   = torch.zeros(EDGE_DIM)
        self.tile_counts   = torch.zeros(TILE_DIM)
        self.param_entropies: Dict[str, List[float]] = defaultdict(list)
        self.steps = 0

    def record(
        self,
        action: str,
        param_idx: Optional[int],
        param_key: Optional[str],
        type_ent: float,
        param_ent: float,
    ) -> None:
        self.action_counts[ACTION_TYPES.index(action)] += 1
        if param_key == "vertex" and param_idx is not None:
            self.vertex_counts[param_idx] += 1
        elif param_key == "edge" and param_idx is not None:
            self.edge_counts[param_idx] += 1
        elif param_key == "tile" and param_idx is not None:
            self.tile_counts[param_idx] += 1
        if param_key:
            self.param_entropies[param_key].append(param_ent)
        self.steps += 1

    def report(self, top_k: int = 5) -> str:
        lines = [f"=== PolicyDebugLogger ({self.steps} steps) ==="]
        total = self.action_counts.sum().item()
        lines.append("Action type frequencies:")
        for i, name in enumerate(ACTION_TYPES):
            pct = 100 * self.action_counts[i].item() / max(total, 1)
            lines.append(f"  {name:20s}: {pct:5.1f}%")

        top_v = self.vertex_counts.topk(min(top_k, VERTEX_DIM))
        lines.append(f"\nTop-{top_k} sampled vertices:")
        for val, idx in zip(top_v.values, top_v.indices):
            lines.append(f"  V{idx.item()}: {val.item():.0f}")

        v_ent = _distribution_entropy(self.vertex_counts)
        max_ent = torch.log(torch.tensor(float(VERTEX_DIM)))
        collapsed = v_ent < 0.5 * max_ent
        lines.append(f"\nVertex entropy: {v_ent:.3f}/{max_ent:.3f} "
                     f"({'COLLAPSED' if collapsed else 'ok'})")

        lines.append("\nMean parameter entropies:")
        for key, ents in self.param_entropies.items():
            lines.append(f"  {key}: {sum(ents)/len(ents):.3f}")
        return "\n".join(lines)

    def reset(self) -> None:
        self.__init__()
