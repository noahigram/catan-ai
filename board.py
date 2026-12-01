from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple
import math
import random


class Resource(Enum):
    WOOD = "wood"
    BRICK = "brick"
    SHEEP = "sheep"
    WHEAT = "wheat"
    ORE = "ore"
    DESERT = "desert"


class PortType(Enum):
    GENERIC = "3:1"
    WOOD = "2:1 Wood"
    BRICK = "2:1 Brick"
    SHEEP = "2:1 Sheep"
    WHEAT = "2:1 Wheat"
    ORE = "2:1 Ore"


_ROLL_PROB: Dict[int, int] = {
    2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1,
}


@dataclass
class Tile:
    q: int
    r: int
    resource: Resource
    number: Optional[int] = None
    has_robber: bool = False

    @property
    def s(self) -> int:
        return -self.q - self.r


@dataclass
class Vertex:
    vid: int
    adjacent_tiles: List[Tuple[int, int]] = field(default_factory=list)
    adjacent_edges: List[int] = field(default_factory=list)
    building: Optional[str] = None  # None, 'settlement', 'city'
    player: Optional[int] = None


@dataclass
class Edge:
    eid: int
    v1: int
    v2: int
    road: bool = False
    player: Optional[int] = None
    is_border: bool = False


@dataclass
class Port:
    port_type: PortType
    v1: int
    v2: int


class Board:
    _HEX_SIZE: float = 1.0

    _RESOURCES: List[Resource] = (
        [Resource.WOOD] * 4
        + [Resource.BRICK] * 3
        + [Resource.SHEEP] * 4
        + [Resource.WHEAT] * 4
        + [Resource.ORE] * 3
        + [Resource.DESERT]
    )

    _NUMBERS: List[int] = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]

    _PORT_TYPES: List[PortType] = [
        PortType.GENERIC,
        PortType.GENERIC,
        PortType.GENERIC,
        PortType.GENERIC,
        PortType.WOOD,
        PortType.BRICK,
        PortType.SHEEP,
        PortType.WHEAT,
        PortType.ORE,
    ]

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self.tiles: Dict[Tuple[int, int], Tile] = {}
        self.vertices: Dict[int, Vertex] = {}
        self.edges: Dict[int, Edge] = {}
        self.ports: List[Port] = []
        self.robber_tile: Optional[Tuple[int, int]] = None
        self._coord_to_vid: Dict[Tuple[float, float], int] = {}
        self._vid_to_coord: Dict[int, Tuple[float, float]] = {}
        self._setup()

    # ── Coordinate helpers ───────────────────────────────────────────────────

    @classmethod
    def _tile_center(cls, q: int, r: int) -> Tuple[float, float]:
        x = cls._HEX_SIZE * 1.5 * q
        y = cls._HEX_SIZE * math.sqrt(3) * (r + q / 2)
        return (x, y)

    @classmethod
    def _tile_corners(cls, q: int, r: int) -> List[Tuple[float, float]]:
        cx, cy = cls._tile_center(q, r)
        return [
            (
                round(cx + cls._HEX_SIZE * math.cos(math.radians(60 * i)), 6),
                round(cy + cls._HEX_SIZE * math.sin(math.radians(60 * i)), 6),
            )
            for i in range(6)
        ]

    @staticmethod
    def _hex_positions() -> List[Tuple[int, int]]:
        return [
            (q, r)
            for q in range(-2, 3)
            for r in range(max(-2, -q - 2), min(2, -q + 2) + 1)
        ]

    # ── Setup ────────────────────────────────────────────────────────────────

    def _setup(self) -> None:
        positions = self._hex_positions()
        resources = self._RESOURCES[:]
        self._rng.shuffle(resources)

        for pos, resource in zip(positions, resources):
            q, r = pos
            tile = Tile(q=q, r=r, resource=resource)
            if resource == Resource.DESERT:
                tile.has_robber = True
                self.robber_tile = pos
            self.tiles[pos] = tile

        self._assign_numbers()
        self._build_topology()
        self._place_ports()

    def _assign_numbers(self) -> None:
        numbers = self._NUMBERS[:]
        non_desert = [pos for pos, t in self.tiles.items() if t.resource != Resource.DESERT]
        self._rng.shuffle(non_desert)
        for pos, num in zip(non_desert, numbers):
            self.tiles[pos].number = num

    def _build_topology(self) -> None:
        vid = 0
        eid = 0
        edge_map: Dict[Tuple[int, int], int] = {}
        edge_tile_count: Dict[int, int] = {}

        for pos, tile in self.tiles.items():
            corners = self._tile_corners(*pos)
            v_ids: List[int] = []

            for coord in corners:
                if coord not in self._coord_to_vid:
                    self._coord_to_vid[coord] = vid
                    self._vid_to_coord[vid] = coord
                    self.vertices[vid] = Vertex(vid=vid)
                    vid += 1
                v = self._coord_to_vid[coord]
                v_ids.append(v)
                if pos not in self.vertices[v].adjacent_tiles:
                    self.vertices[v].adjacent_tiles.append(pos)

            for i in range(6):
                va, vb = v_ids[i], v_ids[(i + 1) % 6]
                key = (min(va, vb), max(va, vb))
                if key not in edge_map:
                    edge_map[key] = eid
                    self.edges[eid] = Edge(eid=eid, v1=key[0], v2=key[1])
                    edge_tile_count[eid] = 0
                    eid += 1
                e = edge_map[key]
                edge_tile_count[e] += 1
                for v in (va, vb):
                    if e not in self.vertices[v].adjacent_edges:
                        self.vertices[v].adjacent_edges.append(e)

        for e, count in edge_tile_count.items():
            self.edges[e].is_border = count == 1

    def _place_ports(self) -> None:
        # Sort border edges by angle from center for even spacing
        border = sorted(
            [e for e in self.edges.values() if e.is_border],
            key=lambda e: math.atan2(
                (self._vid_to_coord[e.v1][1] + self._vid_to_coord[e.v2][1]) / 2,
                (self._vid_to_coord[e.v1][0] + self._vid_to_coord[e.v2][0]) / 2,
            ),
        )
        port_types = self._PORT_TYPES[:]
        self._rng.shuffle(port_types)

        n = len(border)
        step = n // 9
        used: Set[int] = set()
        for i, ptype in enumerate(port_types):
            e = border[(i * step) % n]
            if e.v1 not in used and e.v2 not in used:
                self.ports.append(Port(port_type=ptype, v1=e.v1, v2=e.v2))
                used.add(e.v1)
                used.add(e.v2)

    # ── Game logic ───────────────────────────────────────────────────────────

    def get_valid_settlement_spots(self) -> List[int]:
        valid = []
        for vid, v in self.vertices.items():
            if v.building is not None:
                continue
            neighbors = [
                self.edges[eid].v1 if self.edges[eid].v2 == vid else self.edges[eid].v2
                for eid in v.adjacent_edges
            ]
            if all(self.vertices[n].building is None for n in neighbors):
                valid.append(vid)
        return valid

    def get_valid_road_spots(self, player: int) -> List[int]:
        player_vids = {vid for vid, v in self.vertices.items() if v.player == player}
        player_eids = {eid for eid, e in self.edges.items() if e.player == player}
        valid = []
        for eid, e in self.edges.items():
            if e.road:
                continue
            connected_to_vertex = e.v1 in player_vids or e.v2 in player_vids
            connected_to_road = any(
                {self.edges[pe].v1, self.edges[pe].v2} & {e.v1, e.v2}
                for pe in player_eids
            )
            if connected_to_vertex or connected_to_road:
                valid.append(eid)
        return valid

    def place_settlement(self, vid: int, player: int) -> bool:
        if vid not in self.get_valid_settlement_spots():
            return False
        self.vertices[vid].building = "settlement"
        self.vertices[vid].player = player
        return True

    def upgrade_to_city(self, vid: int, player: int) -> bool:
        v = self.vertices[vid]
        if v.building != "settlement" or v.player != player:
            return False
        v.building = "city"
        return True

    def place_road(self, eid: int, player: int) -> bool:
        if eid not in self.get_valid_road_spots(player):
            return False
        self.edges[eid].road = True
        self.edges[eid].player = player
        return True

    def move_robber(self, q: int, r: int) -> bool:
        if (q, r) not in self.tiles or (q, r) == self.robber_tile:
            return False
        if self.robber_tile:
            self.tiles[self.robber_tile].has_robber = False
        self.tiles[(q, r)].has_robber = True
        self.robber_tile = (q, r)
        return True

    def collect_resources(self, roll: int) -> Dict[int, Dict[Resource, int]]:
        result: Dict[int, Dict[Resource, int]] = {}
        for tile in self.tiles.values():
            if tile.number != roll or tile.has_robber:
                continue
            for vid in self._tile_vertex_ids(tile.q, tile.r):
                v = self.vertices[vid]
                if v.building and v.player is not None:
                    amount = 2 if v.building == "city" else 1
                    result.setdefault(v.player, {})
                    result[v.player][tile.resource] = (
                        result[v.player].get(tile.resource, 0) + amount
                    )
        return result

    def _tile_vertex_ids(self, q: int, r: int) -> List[int]:
        return [
            self._coord_to_vid[c]
            for c in self._tile_corners(q, r)
            if c in self._coord_to_vid
        ]
