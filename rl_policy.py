"""Neural network policy and feature extraction for the RL Catan agent."""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from board import Resource
from game import CatanGame, Phase

# ── Action type vocabulary ────────────────────────────────────────────────────

ACTION_TYPES: List[str] = [
    "end_turn",          # 0 — always valid in ACTION phase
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

# Number-token → probability of being rolled (out of 36 outcomes)
_ROLL_PROB = {2:1, 3:2, 4:3, 5:4, 6:5, 8:5, 9:4, 10:3, 11:2, 12:1}

# ── Feature extraction ────────────────────────────────────────────────────────

def _expected_production(game: CatanGame, pid: int) -> List[float]:
    """Expected units of each resource produced per roll, for player pid."""
    totals = {r: 0.0 for r in Resource if r != Resource.DESERT}
    for vid, v in game.board.vertices.items():
        if v.player != pid or v.building is None:
            continue
        mult = 2.0 if v.building == "city" else 1.0
        for (q, r) in v.adjacent_tiles:
            tile = game.board.tiles[(q, r)]
            if tile.resource == Resource.DESERT or tile.has_robber or tile.number is None:
                continue
            prob = _ROLL_PROB.get(tile.number, 0) / 36.0
            totals[tile.resource] += prob * mult
    # Normalize by max possible (≈ 5 cities on 6/8 tiles ≈ 5×(5/36)≈0.69 → cap at 1)
    cap = 0.70
    return [min(totals[r] / cap, 1.0) for r in (
        Resource.WOOD, Resource.BRICK, Resource.SHEEP, Resource.WHEAT, Resource.ORE
    )]


def _port_access(game: CatanGame, pid: int) -> List[float]:
    """Binary features: [generic_3to1, wood_2to1, brick_2to1, sheep_2to1, wheat_2to1, ore_2to1]."""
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
    """Fraction of my expected production that the robber is currently blocking (0–1)."""
    if game.board.robber_tile is None:
        return 0.0
    q, r = game.board.robber_tile
    blocked = 0.0
    total = 0.0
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


def extract_features(game: CatanGame, pid: int) -> torch.Tensor:
    """Extract a fixed ~37-dim feature vector for player pid."""
    me = game.players[pid]
    others = sorted(
        [p for p in game.players if p.pid != pid],
        key=lambda p: -p.victory_points(game.board),
    )
    my_vp = me.victory_points(game.board)
    opp_vps = [p.victory_points(game.board) for p in others]
    max_opp_vp = max(opp_vps) if opp_vps else 0

    feats = [
        # My resources (5)
        min(me.hand.get(Resource.WOOD, 0), 10) / 10,
        min(me.hand.get(Resource.BRICK, 0), 10) / 10,
        min(me.hand.get(Resource.SHEEP, 0), 10) / 10,
        min(me.hand.get(Resource.WHEAT, 0), 10) / 10,
        min(me.hand.get(Resource.ORE, 0), 10) / 10,
        # My state (5)
        my_vp / 10,
        me.num_settlements / 5,
        me.num_cities / 4,
        me.num_roads / 15,
        min(len(me.dev_cards), 5) / 5,
        # Expected production (5)
        *_expected_production(game, pid),
        # Port access (6)
        *_port_access(game, pid),
        # Robber impact (1)
        _robber_impact(game, pid),
        # Opponents sorted by VP desc (6)
        others[0].victory_points(game.board) / 10, min(others[0].resource_count(), 15) / 15,
        others[1].victory_points(game.board) / 10, min(others[1].resource_count(), 15) / 15,
        others[2].victory_points(game.board) / 10, min(others[2].resource_count(), 15) / 15,
        # Game progress (3)
        min(game._turn_index or 0, 300) / 300,
        len(game._dev_deck) / 25,
        1.0 if game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD) else 0.0,
        # My deficit vs leader (1)
        max(0, max_opp_vp - my_vp) / 10,
        # Achievement cards (4)
        float(me.has_longest_road),
        float(me.has_largest_army),
        game._longest_road_for_player(pid) / 15,
        min(me.knights_played, 14) / 14,
    ]
    return torch.tensor(feats, dtype=torch.float32)


FEATURE_DIM = 36


# ── Action mask ───────────────────────────────────────────────────────────────

def build_action_mask(valid: dict, game: CatanGame, pid: int) -> torch.BoolTensor:
    """Map get_valid_actions() output to a boolean mask over ACTION_TYPES."""
    p = game.players[pid]
    trade = valid.get("trade_options", {})
    mask = [
        True,                                        # 0: end_turn always ok
        bool(valid.get("can_buy_dev_card")),          # 1: buy_dev_card
        bool(valid.get("city_spots")),                # 2: upgrade_city
        bool(valid.get("settlement_spots")),          # 3: build_settlement
        bool(valid.get("road_spots")),                # 4: build_road
        p.hand.get(Resource.WOOD, 0) >= trade.get("WOOD", 5),   # 5: trade_wood
        p.hand.get(Resource.BRICK, 0) >= trade.get("BRICK", 5), # 6: trade_brick
        p.hand.get(Resource.SHEEP, 0) >= trade.get("SHEEP", 5), # 7: trade_sheep
        p.hand.get(Resource.WHEAT, 0) >= trade.get("WHEAT", 5), # 8: trade_wheat
        p.hand.get(Resource.ORE, 0) >= trade.get("ORE", 5),     # 9: trade_ore
        "knight" in valid.get("playable_dev_cards", []),          # 10: play_knight
    ]
    return torch.tensor(mask, dtype=torch.bool)


# ── Heuristic target selectors ────────────────────────────────────────────────

def _vertex_production_score(game: CatanGame, vid: int) -> float:
    """Score a vertex by total expected resource production across adjacent tiles."""
    score = 0.0
    for (q, r) in game.board.vertices[vid].adjacent_tiles:
        tile = game.board.tiles[(q, r)]
        if tile.resource == Resource.DESERT or tile.number is None:
            continue
        score += _ROLL_PROB.get(tile.number, 0)
    return score


def _edge_expansion_score(game: CatanGame, eid: int, pid: int) -> float:
    """Score a road edge by how many new settlement spots it would open."""
    e = game.board.edges[eid]
    new_spots = 0
    for vid in (e.v1, e.v2):
        v = game.board.vertices[vid]
        if v.building is not None:
            continue
        neighbours = [
            game.board.edges[nei_eid].v1 if game.board.edges[nei_eid].v2 == vid
            else game.board.edges[nei_eid].v2
            for nei_eid in v.adjacent_edges
        ]
        distance_ok = all(game.board.vertices[n].building is None for n in neighbours)
        if distance_ok:
            new_spots += 1
    return float(new_spots)


def best_vertex(game: CatanGame, vids: List[int]) -> int:
    return max(vids, key=lambda v: _vertex_production_score(game, v))


def best_edge(game: CatanGame, eids: List[int], pid: int) -> int:
    return max(eids, key=lambda e: _edge_expansion_score(game, e, pid))


def best_trade_want(game: CatanGame, pid: int) -> Resource:
    """Return the resource we most need (lowest expected production among non-zero-ratio)."""
    prod = dict(zip(
        [Resource.WOOD, Resource.BRICK, Resource.SHEEP, Resource.WHEAT, Resource.ORE],
        _expected_production(game, pid),
    ))
    return min(
        [r for r in prod if r != Resource.DESERT],
        key=lambda r: prod[r],
    )


# ── Neural network ────────────────────────────────────────────────────────────

class CatanPolicy(nn.Module):
    def __init__(self, input_dim: int = FEATURE_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor  = nn.Linear(hidden, N_ACTIONS)
        self.critic = nn.Linear(hidden, 1)

    def forward(
        self, x: torch.Tensor, mask: torch.BoolTensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            log_probs: (N_ACTIONS,) log-probabilities over valid actions
            value:     () scalar state value estimate
        """
        h = self.backbone(x)
        logits = self.actor(h)
        # Mask invalid actions by setting their logit to -inf
        logits = logits.masked_fill(~mask, float("-inf"))
        log_probs = F.log_softmax(logits, dim=-1)
        value = self.critic(h).squeeze(-1)
        return log_probs, value

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "CatanPolicy":
        policy = cls(**kwargs)
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        policy.eval()
        return policy
