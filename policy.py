"""Neural network policy and feature extraction for the RL Catan agent.

Contains two policy implementations:
  CatanPolicy     — legacy flat MLP (kept for ablation/comparison).
  GNNCatanPolicy  — active training policy; replaces hand-coded spatial scoring
                    with learned GNN embeddings over the hex graph.

Both share the same two-phase forward pass:
  Phase 1: backbone → type logits + critic value + hidden state h
  Phase 2: param head conditioned on action type → target logits

Joint log probability:  log P(type, param | state) = log P(type | s) + log P(param | type, s)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from board import Resource, PortType, _ROLL_PROB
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
    # Legacy flat-MLP policy. Superseded by GNNCatanPolicy, which replaces the
    # hand-coded spatial scoring with learned GNN embeddings over the hex board.
    # Kept for ablation comparisons; may be removed in a future cleanup.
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


# ── GNN board encoding ────────────────────────────────────────────────────────
#
# Board representation
# --------------------
# Two node types on a bipartite hex graph:
#   Tile nodes   (19): resource type, roll probability, has_robber
#   Vertex nodes (54): building state, ownership, port access, buildability
#
# Two rounds of message passing:
#   Round 1 — tile → vertex:  each vertex aggregates its adjacent tile features,
#             learning pip count + resource diversity.
#   Round 2 — vertex → vertex along road edges: propagates expansion potential,
#             letting the network reason about connectivity two hops out.

# ── GNN node-feature dimensions ───────────────────────────────────────────────

TILE_FEAT_DIM   = 8         # [resource×6, roll_prob, has_robber]
VERTEX_FEAT_DIM = 16        # [building×3, owner×4, buildable×2, has_port, port_type×6]
GNN_EMB_DIM     = 32        # output embedding dimension per vertex
GLOBAL_DIM      = FEATURE_DIM   # stays in sync with FEATURE_DIM above

RESOURCE_ORDER = [
    Resource.WOOD, Resource.BRICK, Resource.SHEEP,
    Resource.WHEAT, Resource.ORE, Resource.DESERT,
]
RESOURCE_IDX: Dict[Resource, int] = {r: i for i, r in enumerate(RESOURCE_ORDER)}

PORT_ORDER = [
    PortType.GENERIC, PortType.WOOD, PortType.BRICK,
    PortType.SHEEP, PortType.WHEAT, PortType.ORE,
]
PORT_IDX: Dict[PortType, int] = {p: i for i, p in enumerate(PORT_ORDER)}


# ── Static board topology ─────────────────────────────────────────────────────

@dataclass
class BoardTopology:
    """Precomputed adjacency tensors invariant to tile randomisation.

    Built once at module load from a canonical game instance; reused for
    every forward pass.
    """
    tile_vertex_adj_T: torch.Tensor   # (54, 19)  — tile→vertex msg-passing
    vertex_adj_norm:   torch.Tensor   # (54, 54)  — degree-normalised for v→v
    edge_v1:           torch.Tensor   # (72,) int64 — v1 index of each edge
    edge_v2:           torch.Tensor   # (72,) int64 — v2 index of each edge
    vertex_port_feats: torch.Tensor   # (54, 7)   — static port one-hot per vertex


def _build_board_topology() -> BoardTopology:
    """Build the static graph topology from a canonical CatanGame."""
    game  = CatanGame(seed=0)
    board = game.board

    n_tiles, n_verts, n_edges = 19, 54, 72

    # Tile → vertex adjacency
    tv = torch.zeros(n_tiles, n_verts)
    for vid, vertex in board.vertices.items():
        for (q, r) in vertex.adjacent_tiles:
            tid = TILE_POS_INDEX[(q, r)]
            tv[tid][vid] = 1.0
    tile_vertex_adj_T = tv.T   # (54, 19)

    # Vertex → vertex adjacency (degree-normalised mean aggregation)
    vv = torch.zeros(n_verts, n_verts)
    for eid, edge in board.edges.items():
        vv[edge.v1][edge.v2] = 1.0
        vv[edge.v2][edge.v1] = 1.0
    deg = vv.sum(dim=1, keepdim=True).clamp(min=1.0)
    vertex_adj_norm = vv / deg   # (54, 54)

    # Edge endpoint indices
    edge_v1 = torch.zeros(n_edges, dtype=torch.long)
    edge_v2 = torch.zeros(n_edges, dtype=torch.long)
    for eid, edge in board.edges.items():
        edge_v1[eid] = edge.v1
        edge_v2[eid] = edge.v2

    # Static port features per vertex (7-dim: has_port + 6 type one-hots)
    vertex_port_feats = torch.zeros(n_verts, 7)
    for port in board.ports:
        pt_idx = PORT_IDX.get(port.port_type, 0)
        for v in (port.v1, port.v2):
            vertex_port_feats[v][6]      = 1.0   # has_port flag
            vertex_port_feats[v][pt_idx] = 1.0   # port type one-hot

    return BoardTopology(
        tile_vertex_adj_T = tile_vertex_adj_T,
        vertex_adj_norm   = vertex_adj_norm,
        edge_v1           = edge_v1,
        edge_v2           = edge_v2,
        vertex_port_feats = vertex_port_feats,
    )


# Computed once on first import; shared across all policy instances.
_TOPOLOGY: Optional["BoardTopology"] = None


def get_topology() -> BoardTopology:
    global _TOPOLOGY
    if _TOPOLOGY is None:
        _TOPOLOGY = _build_board_topology()
    return _TOPOLOGY


# ── GNN per-game feature extraction ──────────────────────────────────────────

def extract_tile_features(game: CatanGame) -> torch.Tensor:
    """(19, 8): [resource×6, roll_prob, has_robber] per tile."""
    feats = torch.zeros(19, TILE_FEAT_DIM)
    for (q, r), tid in TILE_POS_INDEX.items():
        tile = game.board.tiles[(q, r)]
        feats[tid][RESOURCE_IDX.get(tile.resource, 5)] = 1.0
        if tile.number is not None:
            feats[tid][6] = _ROLL_PROB.get(tile.number, 0) / 36.0
        feats[tid][7] = float(tile.has_robber)
    return feats


def extract_vertex_features(game: CatanGame, pid: int) -> torch.Tensor:
    """(54, 9) dynamic vertex features; caller concatenates static port feats.

    Dims: building_none, building_settlement, building_city,
          owner_mine, owner_p1, owner_p2, owner_p3,
          is_buildable, is_city_buildable
    """
    feats = torch.zeros(54, 9)
    valid            = game.get_valid_actions(pid)
    settlement_spots = set(valid.get("settlement_spots", []))
    city_spots       = set(valid.get("city_spots", []))

    for vid, v in game.board.vertices.items():
        if v.building is None:
            feats[vid][0] = 1.0
        elif v.building == "settlement":
            feats[vid][1] = 1.0
        else:
            feats[vid][2] = 1.0
        if v.player is not None:
            feats[vid][3 + (v.player - pid) % 4] = 1.0
        feats[vid][7] = float(vid in settlement_spots)
        feats[vid][8] = float(vid in city_spots)

    return feats


def extract_graph_features(game: CatanGame, pid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (tile_feats (19,8), vertex_feats (54,16)).

    vertex_feats = cat([dynamic_9, static_port_7], dim=-1).
    """
    topo         = get_topology()
    tile_feats   = extract_tile_features(game)
    v_dynamic    = extract_vertex_features(game, pid)
    vertex_feats = torch.cat([v_dynamic, topo.vertex_port_feats], dim=-1)
    return tile_feats, vertex_feats


# Alias kept for callers that imported this name from the old rl_gnn module.
extract_global_features = extract_features


# ── GNN layers ────────────────────────────────────────────────────────────────

class CatanGNN(nn.Module):
    """Two-round message-passing GNN for the Catan hex board.

    Round 1 — tile → vertex (mean aggregation):
        Each vertex collects pip/resource info from its adjacent tiles.
    Round 2 — vertex → vertex along road edges (degree-normalised mean):
        Propagates expansion potential two hops out.
    """

    def __init__(self) -> None:
        super().__init__()
        # Round 1: input = vertex_feats(16) + agg_tile_feats(8)
        self.round1 = nn.Sequential(
            nn.Linear(VERTEX_FEAT_DIM + TILE_FEAT_DIM, GNN_EMB_DIM),
            nn.ReLU(),
        )
        # Round 2: input = v_emb(32) + agg_neighbour_emb(32)
        self.round2 = nn.Sequential(
            nn.Linear(GNN_EMB_DIM + GNN_EMB_DIM, GNN_EMB_DIM),
            nn.ReLU(),
        )

    def forward(
        self,
        tile_feats:   torch.Tensor,    # (19, 8)
        vertex_feats: torch.Tensor,    # (54, 16)
        topo:         BoardTopology,
    ) -> torch.Tensor:
        """Returns per-vertex embeddings (54, GNN_EMB_DIM)."""
        tile_agg = topo.tile_vertex_adj_T @ tile_feats          # (54, 8)
        v_emb    = self.round1(torch.cat([vertex_feats, tile_agg], dim=-1))  # (54, 32)
        v_nbr    = topo.vertex_adj_norm @ v_emb                 # (54, 32)
        v_emb    = self.round2(torch.cat([v_emb, v_nbr], dim=-1))           # (54, 32)
        return v_emb


# ── GNN policy ────────────────────────────────────────────────────────────────

class GNNCatanPolicy(nn.Module):
    """Active training policy. Fuses GNN board embeddings with global state.

    Backbone input = cat([global_feats(39), graph_pool(32)]) = 71 dims.

    Parameter heads:
      vertex / edge / tile  →  per-node score via Linear(emb+act_emb → 1)
      want / victim         →  conventional Linear(hidden+act_emb → dim)

    Checkpoints are NOT compatible with CatanPolicy.
    """

    EMB_DIM = GNN_EMB_DIM    # 32
    ACT_EMB = 16              # action-type embedding size

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.gnn = CatanGNN()

        # Backbone: global(39) + graph_pool(32) → hidden
        self.backbone = nn.Sequential(
            nn.Linear(GLOBAL_DIM + self.EMB_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # Phase 1 heads
        self.type_head        = nn.Linear(hidden, N_ACTIONS)
        self.critic_head      = nn.Linear(hidden, 1)
        self.action_embedding = nn.Embedding(N_ACTIONS, self.ACT_EMB)

        # Per-vertex/edge/tile scorers: emb + type_emb → 1 logit
        self.vertex_scorer = nn.Linear(self.EMB_DIM + self.ACT_EMB, 1)
        self.edge_scorer   = nn.Linear(self.EMB_DIM + self.ACT_EMB, 1)
        self.tile_scorer   = nn.Linear(TILE_FEAT_DIM + self.ACT_EMB, 1)

        # Non-spatial heads (unchanged from CatanPolicy)
        param_in = hidden + self.ACT_EMB
        self.want_head   = nn.Linear(param_in, WANT_DIM)
        self.victim_head = nn.Linear(param_in, VICTIM_DIM)

    # ── Core forward passes ───────────────────────────────────────────────────

    def encode(
        self,
        x_global:     torch.Tensor,
        tile_feats:   torch.Tensor,
        vertex_feats: torch.Tensor,
        topo:         BoardTopology,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (h (hidden,), v_emb (54, EMB_DIM), tile_feats (19, 8))."""
        v_emb     = self.gnn(tile_feats, vertex_feats, topo)
        graph_emb = v_emb.mean(dim=0)
        h         = self.backbone(torch.cat([x_global, graph_emb]))
        return h, v_emb, tile_feats

    def forward_type(
        self,
        x_global:     torch.Tensor,
        tile_feats:   torch.Tensor,
        vertex_feats: torch.Tensor,
        topo:         BoardTopology,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Phase 1: returns (type_logits, value, h, v_emb, tile_feats)."""
        h, v_emb, tf = self.encode(x_global, tile_feats, vertex_feats, topo)
        return (
            self.type_head(h),
            self.critic_head(h).squeeze(-1),
            h,
            v_emb,
            tf,
        )

    def forward_param(
        self,
        h:          torch.Tensor,
        v_emb:      torch.Tensor,
        tile_feats: torch.Tensor,
        type_idx:   int,
        topo:       BoardTopology,
    ) -> Optional[torch.Tensor]:
        """Phase 2: per-node logits conditioned on action type. None for no-param actions."""
        param_key = PARAM_TYPE.get(ACTION_TYPES[type_idx])
        if param_key is None:
            return None

        type_emb = self.action_embedding(torch.tensor(type_idx))

        if param_key == "vertex":
            te = type_emb.unsqueeze(0).expand(54, -1)
            return self.vertex_scorer(torch.cat([v_emb, te], dim=-1)).squeeze(-1)

        if param_key == "edge":
            e_v1  = v_emb[topo.edge_v1]
            e_v2  = v_emb[topo.edge_v2]
            e_emb = (e_v1 + e_v2) / 2.0
            te    = type_emb.unsqueeze(0).expand(72, -1)
            return self.edge_scorer(torch.cat([e_emb, te], dim=-1)).squeeze(-1)

        if param_key == "tile":
            te = type_emb.unsqueeze(0).expand(19, -1)
            return self.tile_scorer(torch.cat([tile_feats, te], dim=-1)).squeeze(-1)

        param_input = torch.cat([h, type_emb])
        if param_key == "want":
            return self.want_head(param_input)
        if param_key == "victim":
            return self.victim_head(param_input)

        raise ValueError(f"Unknown param_key: {param_key}")

    def encode_batch(
        self,
        x_global_batch:     torch.Tensor,   # (N, GLOBAL_DIM)
        tile_feats_batch:   torch.Tensor,   # (N, 19, TILE_FEAT_DIM)
        vertex_feats_batch: torch.Tensor,   # (N, 54, VERTEX_FEAT_DIM)
        topo:               BoardTopology,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched Phase 1 for PPO re-computation. Returns (h, values, v_emb, tile_feats)."""
        tile_agg = torch.einsum("vt,ntf->nvf", topo.tile_vertex_adj_T, tile_feats_batch)
        v_input  = torch.cat([vertex_feats_batch, tile_agg], dim=-1)
        v_emb    = self.gnn.round1(v_input)
        v_nbr    = torch.einsum("uv,nvf->nuf", topo.vertex_adj_norm, v_emb)
        v_emb    = self.gnn.round2(torch.cat([v_emb, v_nbr], dim=-1))

        graph_emb = v_emb.mean(dim=1)
        x_fused   = torch.cat([x_global_batch, graph_emb], dim=-1)
        h         = self.backbone(x_fused)
        return h, self.critic_head(h).squeeze(-1), v_emb, tile_feats_batch

    def forward_param_direct(
        self,
        h:                   torch.Tensor,
        v_emb:               torch.Tensor,
        tile_feats:          torch.Tensor,
        conditioning_action: str,
        head_name:           str,
        topo:                BoardTopology,
    ) -> torch.Tensor:
        """Non-ACTION phase spatial decisions (setup, robber, steal)."""
        type_idx = ACTION_TYPES.index(conditioning_action)
        type_emb = self.action_embedding(torch.tensor(type_idx))

        if head_name == "vertex":
            te = type_emb.unsqueeze(0).expand(54, -1)
            return self.vertex_scorer(torch.cat([v_emb, te], dim=-1)).squeeze(-1)
        if head_name == "edge":
            e_emb = (v_emb[topo.edge_v1] + v_emb[topo.edge_v2]) / 2.0
            te    = type_emb.unsqueeze(0).expand(72, -1)
            return self.edge_scorer(torch.cat([e_emb, te], dim=-1)).squeeze(-1)
        if head_name == "tile":
            te = type_emb.unsqueeze(0).expand(19, -1)
            return self.tile_scorer(torch.cat([tile_feats, te], dim=-1)).squeeze(-1)
        if head_name == "victim":
            return self.victim_head(torch.cat([h, type_emb]))
        if head_name == "want":
            return self.want_head(torch.cat([h, type_emb]))
        raise ValueError(f"Unknown head_name: '{head_name}'")

    # ── Checkpoint helpers ────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "GNNCatanPolicy":
        policy = cls(**kwargs)
        policy.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        policy.eval()
        return policy
