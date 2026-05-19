"""GNN-based policy for Catan RL.

Board representation
--------------------
Two node types on a bipartite hex graph:
  Tile nodes  (19): resource type, roll probability, has_robber
  Vertex nodes (54): building state, ownership, port access, buildability

Two rounds of message passing:
  Round 1 — tile → vertex:  each vertex aggregates its adjacent tile features,
            learning pip count + resource diversity (what the heuristic scores manually).
  Round 2 — vertex → vertex along road edges:  propagates expansion potential,
            letting the network reason about connectivity two hops out.

Fusion
------
Per-vertex embeddings (54 × EMB_DIM) feed directly into per-vertex/per-edge
scorers, giving each candidate a score based on its own spatial context.
A global board embedding (mean-pooled over all vertex embeddings) is
concatenated with existing 36-dim global player features before the backbone,
type head, and critic head.

Validation use
--------------
This module is designed for Phase 1: behavioural-cloning accuracy comparison
against the flat MLP policy.  Integration with rl_agent.py / rl_train.py comes
in Phase 2 once spatial learning is confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from board import Resource, PortType
from rl_policy import (
    ACTION_TYPES, N_ACTIONS, PARAM_TYPE, WANT_RESOURCES,
    WANT_DIM, VICTIM_DIM, TILE_POS_INDEX, _ROLL_PROB,
    FEATURE_DIM,
    extract_features as extract_global_features,
)


# ── Node-feature dimensions ───────────────────────────────────────────────────

TILE_FEAT_DIM   = 8         # [resource×6, roll_prob, has_robber]
VERTEX_FEAT_DIM = 16        # [building×3, owner×4, buildable×2, has_port, port_type×6]
GNN_EMB_DIM     = 32        # output embedding dimension per vertex
GLOBAL_DIM      = FEATURE_DIM  # scalar global features — stays in sync with rl_policy.py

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


# ── Static board topology (fixed across all game seeds) ───────────────────────

@dataclass
class BoardTopology:
    """Precomputed adjacency tensors that are invariant to tile randomisation.

    Computed once at module load from a canonical game instance; reused for
    every forward pass.
    """
    tile_vertex_adj_T: torch.Tensor   # (54, 19)  — tile→vertex msg-passing
    vertex_adj_norm:   torch.Tensor   # (54, 54)  — degree-normalised for v→v
    edge_v1:           torch.Tensor   # (72,) int64 — v1 index of each edge
    edge_v2:           torch.Tensor   # (72,) int64 — v2 index of each edge
    vertex_port_feats: torch.Tensor   # (54, 7)   — static port one-hot per vertex


def _build_board_topology() -> BoardTopology:
    """Build the static graph topology from a canonical CatanGame."""
    from game import CatanGame
    game  = CatanGame(seed=0)
    board = game.board

    n_tiles, n_verts, n_edges = 19, 54, 72

    # ── Tile → vertex adjacency ──
    tv = torch.zeros(n_tiles, n_verts)
    for vid, vertex in board.vertices.items():
        for (q, r) in vertex.adjacent_tiles:
            tid = TILE_POS_INDEX[(q, r)]
            tv[tid][vid] = 1.0
    tile_vertex_adj_T = tv.T   # (54, 19)

    # ── Vertex → vertex adjacency (degree-normalised mean aggregation) ──
    vv = torch.zeros(n_verts, n_verts)
    for eid, edge in board.edges.items():
        vv[edge.v1][edge.v2] = 1.0
        vv[edge.v2][edge.v1] = 1.0
    deg = vv.sum(dim=1, keepdim=True).clamp(min=1.0)
    vertex_adj_norm = vv / deg   # (54, 54)

    # ── Edge endpoint indices ──
    edge_v1 = torch.zeros(n_edges, dtype=torch.long)
    edge_v2 = torch.zeros(n_edges, dtype=torch.long)
    for eid, edge in board.edges.items():
        edge_v1[eid] = edge.v1
        edge_v2[eid] = edge.v2

    # ── Static port features per vertex (7-dim: has_port + 6 type flags) ──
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
_TOPOLOGY: Optional[BoardTopology] = None


def get_topology() -> BoardTopology:
    global _TOPOLOGY
    if _TOPOLOGY is None:
        _TOPOLOGY = _build_board_topology()
    return _TOPOLOGY


# ── Per-game feature extraction ───────────────────────────────────────────────

def extract_tile_features(game) -> torch.Tensor:
    """(19, 8) tensor: [resource×6, roll_prob, has_robber] per tile."""
    feats = torch.zeros(19, TILE_FEAT_DIM)
    for (q, r), tid in TILE_POS_INDEX.items():
        tile = game.board.tiles[(q, r)]
        # Resource one-hot
        feats[tid][RESOURCE_IDX.get(tile.resource, 5)] = 1.0
        # Roll probability (normalised 0–1; 0 for desert / no number)
        if tile.number is not None:
            feats[tid][6] = _ROLL_PROB.get(tile.number, 0) / 36.0
        # Robber
        feats[tid][7] = float(tile.has_robber)
    return feats


def extract_vertex_features(game, pid: int) -> torch.Tensor:
    """(54, 9) dynamic vertex features; caller concatenates static port feats.

    Dims: building_none(1), building_settlement(1), building_city(1),
          owner_mine(1), owner_p1(1), owner_p2(1), owner_p3(1),
          is_buildable(1), is_city_buildable(1)
    """
    feats = torch.zeros(54, 9)
    valid              = game.get_valid_actions(pid)
    settlement_spots   = set(valid.get("settlement_spots", []))
    city_spots         = set(valid.get("city_spots", []))

    for vid, v in game.board.vertices.items():
        # Building type
        if v.building is None:
            feats[vid][0] = 1.0
        elif v.building == "settlement":
            feats[vid][1] = 1.0
        else:                           # city
            feats[vid][2] = 1.0
        # Ownership (relative to pid, so my buildings are always slot 3)
        if v.player is not None:
            feats[vid][3 + (v.player - pid) % 4] = 1.0
        # Buildability
        feats[vid][7] = float(vid in settlement_spots)
        feats[vid][8] = float(vid in city_spots)

    return feats   # (54, 9)


def extract_graph_features(game, pid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (tile_feats (19,8), vertex_feats (54,16)).

    vertex_feats = cat([dynamic_9, static_port_7], dim=-1).
    """
    topo        = get_topology()
    tile_feats  = extract_tile_features(game)                   # (19, 8)
    v_dynamic   = extract_vertex_features(game, pid)            # (54, 9)
    vertex_feats = torch.cat([v_dynamic, topo.vertex_port_feats], dim=-1)  # (54, 16)
    return tile_feats, vertex_feats


# ── GNN layers ────────────────────────────────────────────────────────────────

class CatanGNN(nn.Module):
    """Two-round message-passing GNN for the Catan hex board.

    Round 1 — tile → vertex (mean aggregation):
        Each vertex collects the pip/resource info from its adjacent tiles.
        This replicates the heuristic's _score_vertex computation, but learned.

    Round 2 — vertex → vertex along road edges (degree-normalised mean):
        Propagates expansion potential: a vertex "knows" how good its road
        neighbours are, enabling 2-hop spatial reasoning.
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
        # Round 1: aggregate tile features into each vertex
        tile_agg = topo.tile_vertex_adj_T @ tile_feats   # (54, 8)
        v_emb    = self.round1(torch.cat([vertex_feats, tile_agg], dim=-1))  # (54, 32)

        # Round 2: aggregate neighbour vertex embeddings
        v_nbr = topo.vertex_adj_norm @ v_emb             # (54, 32)
        v_emb = self.round2(torch.cat([v_emb, v_nbr], dim=-1))              # (54, 32)

        return v_emb


# ── GNN policy ────────────────────────────────────────────────────────────────

class GNNCatanPolicy(nn.Module):
    """Policy / value network that fuses GNN board embeddings with global state.

    Backbone input = cat([global_feats(36), graph_pool(32)]) = 68 dims.

    Parameter heads:
      vertex / edge / tile  →  per-node score via Linear(emb+act_emb → 1)
      want / victim         →  conventional Linear(hidden+act_emb → dim)

    Checkpoints are NOT compatible with the original CatanPolicy.
    """

    EMB_DIM = GNN_EMB_DIM    # 32
    ACT_EMB = 16              # action-type embedding size (same as CatanPolicy)

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.gnn = CatanGNN()

        # Backbone: global(36) + graph_pool(32) → hidden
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

        # Per-vertex scorer:  cat([v_emb(32), type_emb(16)]) → 1 logit per vertex
        self.vertex_scorer = nn.Linear(self.EMB_DIM + self.ACT_EMB, 1)
        # Per-edge scorer:   mean of endpoint embs + type_emb → 1 logit per edge
        self.edge_scorer   = nn.Linear(self.EMB_DIM + self.ACT_EMB, 1)
        # Per-tile scorer:   tile_feats(8) + type_emb(16) → 1 logit per tile
        self.tile_scorer   = nn.Linear(TILE_FEAT_DIM + self.ACT_EMB, 1)

        # Non-spatial heads (unchanged from CatanPolicy)
        param_in = hidden + self.ACT_EMB
        self.want_head   = nn.Linear(param_in, WANT_DIM)
        self.victim_head = nn.Linear(param_in, VICTIM_DIM)

    # ── Core forward passes ───────────────────────────────────────────────────

    def encode(
        self,
        x_global:     torch.Tensor,    # (GLOBAL_DIM,)
        tile_feats:   torch.Tensor,    # (19, TILE_FEAT_DIM)
        vertex_feats: torch.Tensor,    # (54, VERTEX_FEAT_DIM)
        topo:         BoardTopology,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full encoding: returns (h, v_emb, tile_feats).

        h        : (hidden,)           — backbone hidden state
        v_emb    : (54, EMB_DIM)       — per-vertex GNN embeddings
        tile_feats: (19, TILE_FEAT_DIM) — passed through for tile scorer
        """
        v_emb     = self.gnn(tile_feats, vertex_feats, topo)   # (54, 32)
        graph_emb = v_emb.mean(dim=0)                           # (32,) — mean pooling

        h = self.backbone(torch.cat([x_global, graph_emb]))     # (hidden,)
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
        h:          torch.Tensor,    # (hidden,)
        v_emb:      torch.Tensor,    # (54, EMB_DIM)
        tile_feats: torch.Tensor,    # (19, TILE_FEAT_DIM)
        type_idx:   int,
        topo:       BoardTopology,
    ) -> Optional[torch.Tensor]:
        """Phase 2: per-node logits conditioned on action type. None for no-param actions."""
        param_key = PARAM_TYPE.get(ACTION_TYPES[type_idx])
        if param_key is None:
            return None

        type_emb = self.action_embedding(torch.tensor(type_idx))   # (16,)

        if param_key == "vertex":
            te = type_emb.unsqueeze(0).expand(54, -1)              # (54, 16)
            return self.vertex_scorer(
                torch.cat([v_emb, te], dim=-1)
            ).squeeze(-1)                                           # (54,)

        if param_key == "edge":
            e_v1  = v_emb[topo.edge_v1]                            # (72, 32)
            e_v2  = v_emb[topo.edge_v2]                            # (72, 32)
            e_emb = (e_v1 + e_v2) / 2.0                           # (72, 32)
            te    = type_emb.unsqueeze(0).expand(72, -1)           # (72, 16)
            return self.edge_scorer(
                torch.cat([e_emb, te], dim=-1)
            ).squeeze(-1)                                           # (72,)

        if param_key == "tile":
            te = type_emb.unsqueeze(0).expand(19, -1)              # (19, 16)
            return self.tile_scorer(
                torch.cat([tile_feats, te], dim=-1)
            ).squeeze(-1)                                           # (19,)

        # Non-spatial heads: want and victim
        param_input = torch.cat([h, type_emb])
        if param_key == "want":
            return self.want_head(param_input)                      # (5,)
        if param_key == "victim":
            return self.victim_head(param_input)                    # (4,)

        raise ValueError(f"Unknown param_key: {param_key}")

    def encode_batch(
        self,
        x_global_batch:     torch.Tensor,   # (N, GLOBAL_DIM)
        tile_feats_batch:   torch.Tensor,   # (N, 19, TILE_FEAT_DIM)
        vertex_feats_batch: torch.Tensor,   # (N, 54, VERTEX_FEAT_DIM)
        topo:               BoardTopology,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched Phase 1 for PPO re-computation. Returns (h, values, v_emb, tile_feats)."""
        # Batched GNN — adjacency matrices are shared across all N game states
        tile_agg = torch.einsum("vt,ntf->nvf", topo.tile_vertex_adj_T, tile_feats_batch)  # (N,54,8)
        v_input  = torch.cat([vertex_feats_batch, tile_agg], dim=-1)                      # (N,54,24)
        v_emb    = self.gnn.round1(v_input)                                               # (N,54,32)
        v_nbr    = torch.einsum("uv,nvf->nuf", topo.vertex_adj_norm, v_emb)               # (N,54,32)
        v_emb    = self.gnn.round2(torch.cat([v_emb, v_nbr], dim=-1))                     # (N,54,32)

        graph_emb = v_emb.mean(dim=1)                                                     # (N,32)
        x_fused   = torch.cat([x_global_batch, graph_emb], dim=-1)                        # (N,68)
        h         = self.backbone(x_fused)                                                # (N,128)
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
        """Non-ACTION phase spatial decisions (setup, robber, steal).

        Bypasses PARAM_TYPE lookup and calls the requested head directly,
        matching CatanPolicy.forward_param_direct behaviour.
        conditioning_action provides the action-type embedding context.
        """
        type_idx = ACTION_TYPES.index(conditioning_action)
        type_emb = self.action_embedding(torch.tensor(type_idx))   # (16,)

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
