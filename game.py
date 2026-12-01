from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
import random

from board import Board, Resource, PortType


# ── Enums ────────────────────────────────────────────────────────────────────

class DevCard(Enum):
    KNIGHT          = "knight"
    ROAD_BUILDING   = "road_building"
    YEAR_OF_PLENTY  = "year_of_plenty"
    MONOPOLY        = "monopoly"
    VICTORY_POINT   = "victory_point"


class Phase(Enum):
    ROLL_FOR_ORDER   = auto()
    SETUP_SETTLEMENT = auto()
    SETUP_ROAD       = auto()
    ROLL             = auto()
    DISCARD          = auto()
    MOVE_ROBBER      = auto()
    STEAL            = auto()
    ACTION           = auto()
    GAME_OVER        = auto()


# ── ActionResult ─────────────────────────────────────────────────────────────

@dataclass
class ActionResult:
    ok: bool
    reason: str = ""
    data: dict = field(default_factory=dict)


# ── Player ───────────────────────────────────────────────────────────────────

@dataclass
class Player:
    pid: int
    color: str
    hand: Dict[Resource, int] = field(
        default_factory=lambda: {r: 0 for r in Resource if r != Resource.DESERT}
    )
    dev_cards: List[DevCard] = field(default_factory=list)
    dev_cards_bought_this_turn: int = 0
    dev_card_played_this_turn: bool = False
    num_settlements: int = 0
    num_cities: int = 0
    num_roads: int = 0
    vp_from_dev_cards: int = 0
    order_roll: Optional[int] = None
    knights_played: int = 0
    has_longest_road: bool = False
    has_largest_army: bool = False

    def resource_count(self) -> int:
        return sum(self.hand.values())

    def has_resources(self, cost: Dict[Resource, int]) -> bool:
        return all(self.hand.get(r, 0) >= amt for r, amt in cost.items())

    def deduct(self, cost: Dict[Resource, int]) -> None:
        for r, amt in cost.items():
            self.hand[r] -= amt

    def add_resources(self, resources: Dict[Resource, int]) -> None:
        for r, amt in resources.items():
            if r != Resource.DESERT:
                self.hand[r] = self.hand.get(r, 0) + amt

    def victory_points(self, board: Board) -> int:
        vp = 0
        for v in board.vertices.values():
            if v.player == self.pid:
                if v.building == "city":
                    vp += 2
                elif v.building == "settlement":
                    vp += 1
        vp += self.vp_from_dev_cards
        if self.has_longest_road:
            vp += 2
        if self.has_largest_army:
            vp += 2
        return vp


# ── CatanGame ─────────────────────────────────────────────────────────────────

_COLORS = ["red", "blue", "orange", "white"]

_SETTLEMENT_COST: Dict[Resource, int] = {
    Resource.WOOD: 1, Resource.BRICK: 1, Resource.SHEEP: 1, Resource.WHEAT: 1,
}
_CITY_COST: Dict[Resource, int] = {Resource.WHEAT: 2, Resource.ORE: 3}
_ROAD_COST: Dict[Resource, int] = {Resource.WOOD: 1, Resource.BRICK: 1}
_DEV_CARD_COST: Dict[Resource, int] = {
    Resource.SHEEP: 1, Resource.WHEAT: 1, Resource.ORE: 1,
}

_DEV_DECK_COMPOSITION: List[DevCard] = (
    [DevCard.KNIGHT] * 14
    + [DevCard.ROAD_BUILDING] * 2
    + [DevCard.YEAR_OF_PLENTY] * 2
    + [DevCard.MONOPOLY] * 2
    + [DevCard.VICTORY_POINT] * 5
)

_WIN_VP = 10
_MAX_SETTLEMENTS = 5
_MAX_CITIES = 4
_MAX_ROADS = 15


class CatanGame:
    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)
        self.board = Board(seed=seed)
        self.players: List[Player] = [
            Player(pid=i, color=_COLORS[i]) for i in range(4)
        ]
        self.phase: Phase = Phase.ROLL_FOR_ORDER

        # Roll-for-order state
        self._order_pending: List[int] = list(range(4))
        self._roll_for_order_results: Dict[int, int] = {}
        self._order_resolved: List[int] = []

        # Setup state
        self._setup_sequence: List[int] = []
        self._setup_index: int = 0
        self._last_placed_setup_vid: Optional[int] = None
        self._second_settlement_vids: Dict[int, int] = {}

        # Main game state
        self._turn_order: List[int] = []
        self._turn_index: int = 0
        self._last_roll: Optional[int] = None

        # Robber / discard state
        self._must_discard: Dict[int, int] = {}
        self._steal_targets: List[int] = []

        # Dev deck
        self._dev_deck: List[DevCard] = _DEV_DECK_COMPOSITION[:]
        self._rng.shuffle(self._dev_deck)

        # Achievement card holders
        self._longest_road_holder: Optional[int] = None
        self._largest_army_holder: Optional[int] = None

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def active_player(self) -> Optional[Player]:
        if self.phase == Phase.ROLL_FOR_ORDER:
            return None
        if self.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            if not self._setup_sequence:
                return None
            return self.players[self._setup_sequence[self._setup_index]]
        if self.phase == Phase.GAME_OVER:
            return None
        if not self._turn_order:
            return None
        return self.players[self._turn_order[self._turn_index]]

    @property
    def winner(self) -> Optional[Player]:
        if self.phase != Phase.GAME_OVER:
            return None
        for p in self.players:
            if p.victory_points(self.board) >= _WIN_VP:
                return p
        return None

    # ── Phase: Roll for order ─────────────────────────────────────────────────

    def roll_for_order(self, pid: int) -> ActionResult:
        if self.phase != Phase.ROLL_FOR_ORDER:
            return ActionResult(ok=False, reason=f"Not in ROLL_FOR_ORDER phase (current: {self.phase.name})")
        if pid not in self._order_pending:
            return ActionResult(ok=False, reason=f"Player {pid} is not pending a roll")

        d1, d2 = self._roll_two_dice()
        total = d1 + d2
        self._roll_for_order_results[pid] = total
        self.players[pid].order_roll = total
        self._order_pending.remove(pid)

        if self._order_pending:
            return ActionResult(ok=True, data={"die1": d1, "die2": d2, "total": total,
                                                "waiting_for": list(self._order_pending)})

        self._resolve_order()
        return ActionResult(ok=True, data={"die1": d1, "die2": d2, "total": total,
                                            "order": list(self._order_resolved),
                                            "waiting_for": list(self._order_pending)})

    def _resolve_order(self) -> None:
        # Group by roll value
        by_roll: Dict[int, List[int]] = {}
        for pid, roll in self._roll_for_order_results.items():
            by_roll.setdefault(roll, []).append(pid)

        tied: List[int] = []
        for pids in by_roll.values():
            if len(pids) > 1:
                tied.extend(pids)

        if tied:
            # Re-queue only the tied players; clear their previous results
            for pid in tied:
                del self._roll_for_order_results[pid]
                self.players[pid].order_roll = None
            self._order_pending = tied
            # Phase stays ROLL_FOR_ORDER
            return

        # No ties — build final order (highest roll first)
        self._order_resolved = sorted(
            self._roll_for_order_results.keys(),
            key=lambda p: self._roll_for_order_results[p],
            reverse=True,
        )
        self._turn_order = list(self._order_resolved)
        self._setup_sequence = self._order_resolved + list(reversed(self._order_resolved))
        self.phase = Phase.SETUP_SETTLEMENT

    # ── Phase: Setup ──────────────────────────────────────────────────────────

    def place_initial_settlement(self, pid: int, vid: int) -> ActionResult:
        if self.phase != Phase.SETUP_SETTLEMENT:
            return ActionResult(ok=False, reason=f"Not in SETUP_SETTLEMENT phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn to place a settlement")
        if vid not in self.board.get_valid_settlement_spots():
            return ActionResult(ok=False, reason=f"Vertex {vid} is not a valid settlement spot")

        ok = self.board.place_settlement(vid, pid)
        if not ok:
            return ActionResult(ok=False, reason="Board rejected settlement placement")

        self.players[pid].num_settlements += 1
        self._last_placed_setup_vid = vid

        # Track second settlement (setup indices 4-7 are the reverse half of the snake)
        if self._setup_index >= 4:
            self._second_settlement_vids[pid] = vid

        self.phase = Phase.SETUP_ROAD
        return ActionResult(ok=True, data={"vid": vid})

    def place_initial_road(self, pid: int, eid: int) -> ActionResult:
        if self.phase != Phase.SETUP_ROAD:
            return ActionResult(ok=False, reason=f"Not in SETUP_ROAD phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn to place a road")

        # Road must touch the settlement just placed
        if self._last_placed_setup_vid is None:
            return ActionResult(ok=False, reason="No settlement was placed before this road")
        e = self.board.edges.get(eid)
        if e is None:
            return ActionResult(ok=False, reason=f"Edge {eid} does not exist")
        if self._last_placed_setup_vid not in (e.v1, e.v2):
            return ActionResult(ok=False, reason="Road must be adjacent to the settlement just placed")

        ok = self.board.place_road(eid, pid)
        if not ok:
            return ActionResult(ok=False, reason="Board rejected road placement")

        self.players[pid].num_roads += 1
        self._setup_index += 1

        if self._setup_index == 8:
            self._grant_second_settlement_resources()
            self._turn_index = 0
            self.phase = Phase.ROLL
        else:
            self.phase = Phase.SETUP_SETTLEMENT

        return ActionResult(ok=True, data={"eid": eid, "setup_index": self._setup_index})

    def _grant_second_settlement_resources(self) -> None:
        for pid, vid in self._second_settlement_vids.items():
            resources: Dict[Resource, int] = {}
            for (q, r) in self.board.vertices[vid].adjacent_tiles:
                tile = self.board.tiles[(q, r)]
                if tile.resource != Resource.DESERT:
                    resources[tile.resource] = resources.get(tile.resource, 0) + 1
            self.players[pid].add_resources(resources)

    # ── Phase: Roll ───────────────────────────────────────────────────────────

    def roll_dice(self, pid: int) -> ActionResult:
        if self.phase != Phase.ROLL:
            return ActionResult(ok=False, reason=f"Not in ROLL phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn to roll")

        d1, d2 = self._roll_two_dice()
        total = d1 + d2
        self._last_roll = total

        if total == 7:
            self._must_discard = {
                p.pid: p.resource_count() // 2
                for p in self.players
                if p.resource_count() > 7
            }
            if self._must_discard:
                self.phase = Phase.DISCARD
            else:
                self.phase = Phase.MOVE_ROBBER
        else:
            earnings = self.board.collect_resources(total)
            for recv_pid, resources in earnings.items():
                self.players[recv_pid].add_resources(resources)
            self.phase = Phase.ACTION

        return ActionResult(ok=True, data={"die1": d1, "die2": d2, "total": total})

    # ── Phase: Discard ────────────────────────────────────────────────────────

    def discard(self, pid: int, resources: Dict[Resource, int]) -> ActionResult:
        if self.phase != Phase.DISCARD:
            return ActionResult(ok=False, reason=f"Not in DISCARD phase (current: {self.phase.name})")
        if pid not in self._must_discard:
            return ActionResult(ok=False, reason=f"Player {pid} does not need to discard")

        required = self._must_discard[pid]
        given = sum(resources.values())
        if given != required:
            return ActionResult(ok=False, reason=f"Must discard exactly {required} cards (got {given})")
        if not self.players[pid].has_resources(resources):
            return ActionResult(ok=False, reason="Player does not have the specified resources")

        self.players[pid].deduct(resources)
        del self._must_discard[pid]

        if not self._must_discard:
            self.phase = Phase.MOVE_ROBBER

        return ActionResult(ok=True, data={"remaining_discards": list(self._must_discard.keys())})

    # ── Phase: Move robber ────────────────────────────────────────────────────

    def move_robber(self, pid: int, q: int, r: int) -> ActionResult:
        if self.phase != Phase.MOVE_ROBBER:
            return ActionResult(ok=False, reason=f"Not in MOVE_ROBBER phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn to move robber")

        ok = self.board.move_robber(q, r)
        if not ok:
            return ActionResult(ok=False, reason=f"Cannot move robber to ({q},{r})")

        # Determine who can be stolen from
        self._steal_targets = []
        for vid in self.board._tile_vertex_ids(q, r):
            v = self.board.vertices[vid]
            if (v.player is not None
                    and v.player != pid
                    and v.player not in self._steal_targets
                    and self.players[v.player].resource_count() > 0):
                self._steal_targets.append(v.player)

        if self._steal_targets:
            self.phase = Phase.STEAL
        else:
            self.phase = Phase.ACTION

        return ActionResult(ok=True, data={"steal_targets": list(self._steal_targets)})

    # ── Phase: Steal ──────────────────────────────────────────────────────────

    def steal(self, pid: int, target_pid: int) -> ActionResult:
        if self.phase != Phase.STEAL:
            return ActionResult(ok=False, reason=f"Not in STEAL phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn to steal")
        if target_pid not in self._steal_targets:
            return ActionResult(ok=False, reason=f"Player {target_pid} is not a valid steal target")

        available = [
            r for r, cnt in self.players[target_pid].hand.items() for _ in range(cnt)
        ]
        if not available:
            self._steal_targets = []
            self.phase = Phase.ACTION
            return ActionResult(ok=False, reason="Target has no resources to steal")

        stolen = self._rng.choice(available)
        self.players[target_pid].hand[stolen] -= 1
        self.players[pid].hand[stolen] = self.players[pid].hand.get(stolen, 0) + 1
        self._steal_targets = []
        self.phase = Phase.ACTION

        return ActionResult(ok=True, data={"stolen_resource": stolen.value})

    def skip_steal(self, pid: int) -> ActionResult:
        if self.phase != Phase.STEAL:
            return ActionResult(ok=False, reason=f"Not in STEAL phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn")
        self._steal_targets = []
        self.phase = Phase.ACTION
        return ActionResult(ok=True)

    # ── Phase: Action ─────────────────────────────────────────────────────────

    def build_settlement(self, pid: int, vid: int) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err
        p = self.players[pid]
        if not p.has_resources(_SETTLEMENT_COST):
            return ActionResult(ok=False, reason="Insufficient resources for settlement")
        if p.num_settlements >= _MAX_SETTLEMENTS:
            return ActionResult(ok=False, reason=f"Cannot have more than {_MAX_SETTLEMENTS} settlements")
        if vid not in self.board.get_valid_settlement_spots():
            return ActionResult(ok=False, reason=f"Vertex {vid} violates distance rule or is occupied")
        # Road connectivity required in production phase
        road_connected = any(
            self.board.edges[eid].player == pid
            for eid in self.board.vertices[vid].adjacent_edges
        )
        if not road_connected:
            return ActionResult(ok=False, reason="Settlement must be connected to an existing road")

        ok = self.board.place_settlement(vid, pid)
        if not ok:
            return ActionResult(ok=False, reason="Board rejected settlement placement")

        p.deduct(_SETTLEMENT_COST)
        p.num_settlements += 1
        self._check_win(pid)
        return ActionResult(ok=True, data={"vid": vid})

    def upgrade_to_city(self, pid: int, vid: int) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err
        p = self.players[pid]
        if not p.has_resources(_CITY_COST):
            return ActionResult(ok=False, reason="Insufficient resources for city")
        if p.num_cities >= _MAX_CITIES:
            return ActionResult(ok=False, reason=f"Cannot have more than {_MAX_CITIES} cities")
        v = self.board.vertices.get(vid)
        if v is None or v.building != "settlement" or v.player != pid:
            return ActionResult(ok=False, reason=f"Vertex {vid} is not player {pid}'s settlement")

        ok = self.board.upgrade_to_city(vid, pid)
        if not ok:
            return ActionResult(ok=False, reason="Board rejected city upgrade")

        p.deduct(_CITY_COST)
        p.num_settlements -= 1
        p.num_cities += 1
        self._check_win(pid)
        return ActionResult(ok=True, data={"vid": vid})

    def build_road(self, pid: int, eid: int) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err
        p = self.players[pid]
        if not p.has_resources(_ROAD_COST):
            return ActionResult(ok=False, reason="Insufficient resources for road")
        if p.num_roads >= _MAX_ROADS:
            return ActionResult(ok=False, reason=f"Cannot have more than {_MAX_ROADS} roads")
        if eid not in self.board.get_valid_road_spots(pid):
            return ActionResult(ok=False, reason=f"Edge {eid} is not a valid road spot for player {pid}")

        ok = self.board.place_road(eid, pid)
        if not ok:
            return ActionResult(ok=False, reason="Board rejected road placement")

        p.deduct(_ROAD_COST)
        p.num_roads += 1
        self._update_longest_road(pid)
        self._check_win(pid)
        return ActionResult(ok=True, data={"eid": eid})

    def buy_dev_card(self, pid: int) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err
        p = self.players[pid]
        if not p.has_resources(_DEV_CARD_COST):
            return ActionResult(ok=False, reason="Insufficient resources for development card")
        if p.dev_cards_bought_this_turn >= 1:
            return ActionResult(ok=False, reason="Can only buy one development card per turn")
        if not self._dev_deck:
            return ActionResult(ok=False, reason="Development card deck is empty")

        card = self._dev_deck.pop()
        p.deduct(_DEV_CARD_COST)
        p.dev_cards.append(card)
        p.dev_cards_bought_this_turn += 1
        return ActionResult(ok=True, data={"card": card.value})

    def play_dev_card(self, pid: int, card: DevCard) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err
        p = self.players[pid]
        if card not in p.dev_cards:
            return ActionResult(ok=False, reason=f"Player {pid} does not have a {card.value} card")
        if p.dev_card_played_this_turn:
            return ActionResult(ok=False, reason="Can only play one development card per turn")

        p.dev_cards.remove(card)
        p.dev_card_played_this_turn = True

        if card == DevCard.KNIGHT:
            p.knights_played += 1
            self._update_largest_army(pid)
            self._check_win(pid)
            self.phase = Phase.MOVE_ROBBER
            return ActionResult(ok=True, data={"card": "knight"})

        if card == DevCard.VICTORY_POINT:
            p.vp_from_dev_cards += 1
            self._check_win(pid)
            return ActionResult(ok=True, data={"card": card.value})

        return ActionResult(ok=True, data={"card": card.value, "effect": "stub – no effect yet"})

    def maritime_trade(
        self,
        pid: int,
        give_resource: Resource,
        give_count: int,
        want_resource: Resource,
    ) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err
        if give_resource == want_resource:
            return ActionResult(ok=False, reason="Cannot trade a resource for itself")
        if want_resource == Resource.DESERT:
            return ActionResult(ok=False, reason="Cannot receive desert as a resource")
        if give_resource == Resource.DESERT:
            return ActionResult(ok=False, reason="Cannot trade desert")

        required = self._get_trade_ratio(pid, give_resource)
        if give_count != required:
            return ActionResult(ok=False, reason=f"Must give exactly {required} {give_resource.value} for this trade")
        if not self.players[pid].has_resources({give_resource: give_count}):
            return ActionResult(ok=False, reason=f"Insufficient {give_resource.value}")

        self.players[pid].hand[give_resource] -= give_count
        self.players[pid].hand[want_resource] = self.players[pid].hand.get(want_resource, 0) + 1
        return ActionResult(ok=True, data={"gave": give_resource.value, "received": want_resource.value})

    def end_turn(self, pid: int) -> ActionResult:
        err = self._check_action_precondition(pid)
        if err:
            return err

        p = self.players[pid]
        p.dev_cards_bought_this_turn = 0
        p.dev_card_played_this_turn = False

        self._turn_index = (self._turn_index + 1) % 4
        self._last_roll = None
        self.phase = Phase.ROLL

        return ActionResult(ok=True, data={"next_player": self._turn_order[self._turn_index]})

    # ── Observability ─────────────────────────────────────────────────────────

    def get_state(self) -> dict:
        ap = self.active_player
        return {
            "phase": self.phase.name,
            "active_player": ap.pid if ap else None,
            "turn_order": list(self._turn_order),
            "setup_index": self._setup_index,
            "must_discard": dict(self._must_discard),
            "steal_targets": list(self._steal_targets),
            "last_roll": self._last_roll,
            "dev_deck_remaining": len(self._dev_deck),
            "robber_tile": self.board.robber_tile,
            "winner": self.winner.pid if self.winner else None,
            "longest_road_holder": self._longest_road_holder,
            "largest_army_holder": self._largest_army_holder,
            "players": [
                {
                    "pid": p.pid,
                    "color": p.color,
                    "hand": {r.name: cnt for r, cnt in p.hand.items()},
                    "hand_size": p.resource_count(),
                    "vp": p.victory_points(self.board),
                    "num_settlements": p.num_settlements,
                    "num_cities": p.num_cities,
                    "num_roads": p.num_roads,
                    "dev_cards_count": len(p.dev_cards),
                    "dev_cards_bought_this_turn": p.dev_cards_bought_this_turn,
                    "knights_played": p.knights_played,
                    "has_longest_road": p.has_longest_road,
                    "has_largest_army": p.has_largest_army,
                }
                for p in self.players
            ],
        }

    def get_valid_actions(self, pid: int) -> dict:
        if self.phase == Phase.ROLL_FOR_ORDER:
            return {"roll_for_order": pid in self._order_pending}

        if self.phase == Phase.SETUP_SETTLEMENT:
            if self.active_player and self.active_player.pid == pid:
                return {"place_initial_settlement": self.board.get_valid_settlement_spots()}
            return {}

        if self.phase == Phase.SETUP_ROAD:
            if self.active_player and self.active_player.pid == pid and self._last_placed_setup_vid is not None:
                vid = self._last_placed_setup_vid
                adjacent = [
                    eid for eid in self.board.vertices[vid].adjacent_edges
                    if not self.board.edges[eid].road
                ]
                return {"place_initial_road": adjacent}
            return {}

        if self.phase == Phase.ROLL:
            if self.active_player and self.active_player.pid == pid:
                return {"roll_dice": True}
            return {}

        if self.phase == Phase.DISCARD:
            if pid in self._must_discard:
                return {"discard": self._must_discard[pid]}
            return {}

        if self.phase == Phase.MOVE_ROBBER:
            if self.active_player and self.active_player.pid == pid:
                valid = [pos for pos in self.board.tiles if pos != self.board.robber_tile]
                return {"move_robber": valid}
            return {}

        if self.phase == Phase.STEAL:
            if self.active_player and self.active_player.pid == pid:
                return {"steal": list(self._steal_targets), "skip_steal": True}
            return {}

        if self.phase == Phase.ACTION:
            if self.active_player and self.active_player.pid == pid:
                return self._compute_action_options(pid)
            return {}

        return {}

    def _compute_action_options(self, pid: int) -> dict:
        p = self.players[pid]
        b = self.board

        # Settlement spots: distance rule + road connectivity
        road_vids = {
            b.edges[eid].v1 for eid in b.edges if b.edges[eid].player == pid
        } | {
            b.edges[eid].v2 for eid in b.edges if b.edges[eid].player == pid
        }
        settlement_spots = [
            vid for vid in b.get_valid_settlement_spots()
            if vid in road_vids
        ] if p.has_resources(_SETTLEMENT_COST) and p.num_settlements < _MAX_SETTLEMENTS else []

        city_spots = [
            vid for vid, v in b.vertices.items()
            if v.player == pid and v.building == "settlement"
        ] if p.has_resources(_CITY_COST) and p.num_cities < _MAX_CITIES else []

        road_spots = (
            b.get_valid_road_spots(pid)
            if p.has_resources(_ROAD_COST) and p.num_roads < _MAX_ROADS
            else []
        )

        trade_options = {
            r.name: self._get_trade_ratio(pid, r)
            for r in Resource
            if r != Resource.DESERT
        }

        return {
            "settlement_spots": settlement_spots,
            "city_spots": city_spots,
            "road_spots": road_spots,
            "can_buy_dev_card": (
                p.has_resources(_DEV_CARD_COST)
                and p.dev_cards_bought_this_turn < 1
                and len(self._dev_deck) > 0
            ),
            "playable_dev_cards": [c.value for c in p.dev_cards] if not p.dev_card_played_this_turn else [],
            "trade_options": trade_options,
            "end_turn": True,
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    def _roll_two_dice(self) -> Tuple[int, int]:
        return self._rng.randint(1, 6), self._rng.randint(1, 6)

    def _check_action_precondition(self, pid: int) -> Optional[ActionResult]:
        if self.phase != Phase.ACTION:
            return ActionResult(ok=False, reason=f"Not in ACTION phase (current: {self.phase.name})")
        if self.active_player is None or self.active_player.pid != pid:
            return ActionResult(ok=False, reason=f"Not player {pid}'s turn")
        return None

    def _get_trade_ratio(self, pid: int, resource: Resource) -> int:
        ratio = 4
        for port in self.board.ports:
            if not (
                (self.board.vertices[port.v1].player == pid and self.board.vertices[port.v1].building)
                or (self.board.vertices[port.v2].player == pid and self.board.vertices[port.v2].building)
            ):
                continue
            if port.port_type == PortType.GENERIC:
                ratio = min(ratio, 3)
            elif port.port_type.name == resource.name:
                ratio = min(ratio, 2)
        return ratio

    def _check_win(self, pid: int) -> None:
        if self.players[pid].victory_points(self.board) >= _WIN_VP:
            self.phase = Phase.GAME_OVER

    # ── Achievement card helpers ───────────────────────────────────────────────

    def _longest_road_for_player(self, pid: int) -> int:
        """DFS to find the longest continuous road path for a player."""
        player_edges = {
            eid for eid, e in self.board.edges.items()
            if e.road and e.player == pid
        }
        if not player_edges:
            return 0

        def dfs(vid: int, used: set) -> int:
            best = 0
            for eid in self.board.vertices[vid].adjacent_edges:
                if eid not in player_edges or eid in used:
                    continue
                e = self.board.edges[eid]
                nxt = e.v2 if e.v1 == vid else e.v1
                nxt_v = self.board.vertices[nxt]
                used.add(eid)
                if nxt_v.building is not None and nxt_v.player != pid:
                    length = 1  # blocked by opponent — count edge but cannot continue
                else:
                    length = 1 + dfs(nxt, used)
                best = max(best, length)
                used.discard(eid)
            return best

        best = 0
        seen: set = set()
        for eid in player_edges:
            e = self.board.edges[eid]
            for vid in (e.v1, e.v2):
                if vid not in seen:
                    seen.add(vid)
                    best = max(best, dfs(vid, set()))
        return best

    def _update_longest_road(self, pid: int) -> None:
        """Transfer Longest Road card after pid places a road."""
        my_len = self._longest_road_for_player(pid)
        current = self._longest_road_holder

        if current is None:
            if my_len >= 5:
                self.players[pid].has_longest_road = True
                self._longest_road_holder = pid
        elif current != pid:
            holder_len = self._longest_road_for_player(current)
            if my_len > holder_len:
                self.players[current].has_longest_road = False
                self.players[pid].has_longest_road = True
                self._longest_road_holder = pid

    def _update_largest_army(self, pid: int) -> None:
        """Transfer Largest Army card after pid plays a knight."""
        my_count = self.players[pid].knights_played
        current = self._largest_army_holder

        if current is None:
            if my_count >= 3:
                self.players[pid].has_largest_army = True
                self._largest_army_holder = pid
        elif current != pid:
            holder_count = self.players[current].knights_played
            if my_count > holder_count:
                self.players[current].has_largest_army = False
                self.players[pid].has_largest_army = True
                self._largest_army_holder = pid


# ── Standalone game runner ────────────────────────────────────────────────────

def run_game(game: "CatanGame", agents: list, max_steps: int = 3000) -> int:
    """Advance a game to completion using the provided agent list.

    Returns the winning player pid, or -1 if the turn limit is reached.
    Agents are duck-typed: any object with an act(game) method is valid.
    """
    while game.phase == Phase.ROLL_FOR_ORDER:
        for pid in list(game._order_pending):
            agents[pid].act(game)

    while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        if game.active_player:
            agents[game.active_player.pid].act(game)

    steps = 0
    while game.phase != Phase.GAME_OVER and steps < max_steps:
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

    return game.winner.pid if game.winner else -1
