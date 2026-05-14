"""HeuristicAgent — a strong rule-based Catan player used as RL training opponent."""
from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Optional, Tuple

from board import Resource
from game import CatanGame, Phase, DevCard

# Roll probability table (number of ways to roll that value out of 36)
_ROLL_PROB: Dict[int, int] = {
    2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1,
}

# Resource value weights for discard / trade scoring
_CITY_COST    = {Resource.WHEAT: 2, Resource.ORE: 3}
_SETTLE_COST  = {Resource.WOOD: 1, Resource.BRICK: 1, Resource.SHEEP: 1, Resource.WHEAT: 1}
_ROAD_COST    = {Resource.WOOD: 1, Resource.BRICK: 1}
_DEV_COST     = {Resource.SHEEP: 1, Resource.WHEAT: 1, Resource.ORE: 1}


class HeuristicAgent:
    """Significantly stronger than RandomAgent. Key improvements over the greedy baseline:

    1. Scored setup placement (production value + resource diversity)
    2. Directed road building toward the best future settlement spot
    3. Best-spot selection for settlements and cities (argmax production score)
    4. Targeted robber: blocks the current leader's most valuable tile
    5. Strategic steal: takes from the opponent with the most cards
    6. Need-based trading: trades toward the next planned build
    7. Strategic discard: keeps resources that match the current game plan
    8. Dev card timing: only buys near end-game when building is blocked
    """

    def __init__(self, pid: int, seed: Optional[int] = None) -> None:
        self.pid = pid
        self._rng = random.Random(seed)

    # ── Public interface ──────────────────────────────────────────────────────

    def act(self, game: CatanGame) -> List[str]:
        phase = game.phase
        pid = self.pid

        if phase == Phase.ROLL_FOR_ORDER:
            if pid not in game._order_pending:
                return []
            r = game.roll_for_order(pid)
            return [f"P{pid} rolled {r.data['total']} for order"] if r.ok else []

        active = game.active_player
        if phase != Phase.DISCARD and (active is None or active.pid != pid):
            return []

        if phase == Phase.SETUP_SETTLEMENT:
            return self._setup_settlement(game)
        if phase == Phase.SETUP_ROAD:
            return self._setup_road(game)
        if phase == Phase.ROLL:
            r = game.roll_dice(pid)
            return [f"P{pid} rolled {r.data['total']}"] if r.ok else []
        if phase == Phase.DISCARD:
            return self._smart_discard(game)
        if phase == Phase.MOVE_ROBBER:
            return self._targeted_robber(game)
        if phase == Phase.STEAL:
            return self._smart_steal(game)
        if phase == Phase.ACTION:
            return self._action_phase(game)
        return []

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _setup_settlement(self, game: CatanGame) -> List[str]:
        spots = game.board.get_valid_settlement_spots()
        if not spots:
            return []
        vid = max(spots, key=lambda v: self._score_vertex_setup(game, v))
        r = game.place_initial_settlement(self.pid, vid)
        return [f"P{self.pid} placed settlement at V{vid}"] if r.ok else []

    def _setup_road(self, game: CatanGame) -> List[str]:
        edges = game.get_valid_actions(self.pid).get("place_initial_road", [])
        if not edges:
            return []
        # Pick the edge that points toward the best unoccupied future settlement spot
        target = self._best_unoccupied_vertex(game)
        if target is not None:
            eid = self._best_edge_toward(game, edges, target)
        else:
            eid = self._rng.choice(edges)
        r = game.place_initial_road(self.pid, eid)
        return [f"P{self.pid} placed road at E{eid}"] if r.ok else []

    # ── Robber + steal ────────────────────────────────────────────────────────

    def _targeted_robber(self, game: CatanGame) -> List[str]:
        """Block the current leader's most productive tile."""
        pid = self.pid
        others = [p for p in game.players if p.pid != pid]
        leader = max(others, key=lambda p: p.victory_points(game.board))
        valid = [pos for pos in game.board.tiles if pos != game.board.robber_tile]

        best_pos, best_score = valid[0], -1
        for pos in valid:
            tile = game.board.tiles[pos]
            if tile.number is None:
                continue
            # Prefer tiles where the leader has a settlement/city
            multiplier = sum(
                (2 if game.board.vertices[v].building == "city" else 1)
                for v in game.board._tile_vertex_ids(*pos)
                if game.board.vertices[v].player == leader.pid
            )
            if multiplier == 0:
                continue
            score = _ROLL_PROB.get(tile.number, 0) * multiplier
            if score > best_score:
                best_score, best_pos = score, pos

        r = game.move_robber(pid, *best_pos)
        return [f"P{pid} moved robber to {best_pos} (targeting P{leader.pid})"] if r.ok else []

    def _smart_steal(self, game: CatanGame) -> List[str]:
        targets = game._steal_targets
        if not targets:
            game.skip_steal(self.pid)
            return [f"P{self.pid} skipped steal"]
        # Steal from whoever has the most cards
        target = max(targets, key=lambda t: game.players[t].resource_count())
        r = game.steal(self.pid, target)
        return [f"P{self.pid} stole from P{target}"] if r.ok else []

    # ── Discard ────────────────────────────────────────────────────────────────

    def _smart_discard(self, game: CatanGame) -> List[str]:
        pid = self.pid
        if pid not in game._must_discard:
            return []
        count = game._must_discard[pid]
        hand = dict(game.players[pid].hand)

        # Score each resource by how much we want to KEEP it
        strategy = self._strategy(game)
        keep_scores = self._keep_scores(strategy)

        # Build pool sorted by ascending keep score (discard low-value first)
        pool: List[Tuple[int, Resource]] = []
        for r, cnt in hand.items():
            for _ in range(cnt):
                pool.append((keep_scores.get(r, 0), r))
        pool.sort(key=lambda x: x[0])

        result: Dict[Resource, int] = {}
        for _, res in pool[:count]:
            result[res] = result.get(res, 0) + 1

        r = game.discard(pid, result)
        return [f"P{pid} discarded {count}"] if r.ok else []

    @staticmethod
    def _keep_scores(strategy: str) -> Dict[Resource, int]:
        if strategy == "consolidate":
            return {
                Resource.WHEAT: 9, Resource.ORE: 9,
                Resource.SHEEP: 4, Resource.WOOD: 2, Resource.BRICK: 2,
            }
        else:  # expand
            return {
                Resource.WOOD: 8, Resource.BRICK: 8, Resource.WHEAT: 7,
                Resource.SHEEP: 6, Resource.ORE: 3,
            }

    # ── Action phase ───────────────────────────────────────────────────────────

    def _action_phase(self, game: CatanGame) -> List[str]:
        events: List[str] = []
        events.extend(self._smart_trades(game))

        for _ in range(12):
            if game.phase != Phase.ACTION:
                break
            valid = game.get_valid_actions(self.pid)
            acted = False
            strategy = self._strategy(game)

            # Always try to play a knight first if it's useful
            if self._try_play_knight(game, valid, events):
                # Knight transitions phase to MOVE_ROBBER — exit loop
                break

            if strategy == "consolidate":
                acted = (
                    self._try_city(game, valid, events)
                    or self._try_settlement(game, valid, events)
                    or self._try_road(game, valid, events)
                    or self._try_dev_card(game, valid, events)
                )
            else:  # expand
                acted = (
                    self._try_settlement(game, valid, events)
                    or self._try_city(game, valid, events)
                    or self._try_road(game, valid, events)
                    or self._try_dev_card(game, valid, events)
                )

            if not acted:
                break

        if game.phase == Phase.ACTION:
            game.end_turn(self.pid)
        return events

    def _try_play_knight(self, game: CatanGame, valid: dict, events: list) -> bool:
        """Play a knight when it's tactically useful. Returns True if played (phase changes)."""
        cards = valid.get("playable_dev_cards", [])
        if "knight" not in cards:
            return False

        pid = self.pid
        me = game.players[pid]

        # Condition 1: robber is blocking one of my tiles
        robber_tile = game.board.robber_tile
        if robber_tile:
            my_vids = {vid for vid, v in game.board.vertices.items() if v.player == pid}
            robber_on_my_tile = any(
                vid in my_vids
                for vid in game.board._tile_vertex_ids(*robber_tile)
            )
        else:
            robber_on_my_tile = False

        # Condition 2: playing puts us at 3 knights and nobody has Largest Army yet
        would_claim_army = (
            me.knights_played + 1 >= 3
            and game._largest_army_holder is None
        )

        if robber_on_my_tile or would_claim_army:
            r = game.play_dev_card(pid, DevCard.KNIGHT)
            if r.ok:
                events.append(f"P{pid} played Knight")
                return True
        return False

    def _try_city(self, game, valid, events) -> bool:
        spots = valid.get("city_spots", [])
        if not spots:
            return False
        vid = max(spots, key=lambda v: self._score_vertex(game, v))
        r = game.upgrade_to_city(self.pid, vid)
        if r.ok:
            vp = game.players[self.pid].victory_points(game.board)
            events.append(f"P{self.pid} upgraded city at V{vid} → {vp} VP")
            return True
        return False

    def _try_settlement(self, game, valid, events) -> bool:
        spots = valid.get("settlement_spots", [])
        if not spots:
            return False
        vid = max(spots, key=lambda v: self._score_vertex(game, v))
        r = game.build_settlement(self.pid, vid)
        if r.ok:
            vp = game.players[self.pid].victory_points(game.board)
            events.append(f"P{self.pid} built settlement at V{vid} → {vp} VP")
            return True
        return False

    def _try_road(self, game, valid, events) -> bool:
        spots = valid.get("road_spots", [])
        if not spots:
            return False
        target = self._best_unoccupied_vertex(game)
        eid = self._best_edge_toward(game, spots, target) if target else self._rng.choice(spots)
        r = game.build_road(self.pid, eid)
        if r.ok:
            events.append(f"P{self.pid} built road at E{eid}")
            return True
        return False

    def _try_dev_card(self, game, valid, events) -> bool:
        if not valid.get("can_buy_dev_card"):
            return False
        vp = game.players[self.pid].victory_points(game.board)
        # Only buy dev cards when close to winning or no better option exists
        if vp < 5:
            return False
        r = game.buy_dev_card(self.pid)
        if r.ok:
            events.append(f"P{self.pid} bought dev card ({r.data['card']})")
            return True
        return False

    # ── Trading ────────────────────────────────────────────────────────────────

    def _smart_trades(self, game: CatanGame) -> List[str]:
        """Trade excess resources toward the next planned build."""
        events: List[str] = []
        pid = self.pid
        p = game.players[pid]

        for _ in range(4):
            deficit = self._build_deficit(game)
            if not deficit:
                break

            # Want the resource we're most short on
            want = max(deficit, key=lambda r: deficit[r])
            if want == Resource.DESERT:
                break

            # Give the resource we have most surplus of (that isn't wanted)
            non_desert = [r for r in Resource if r != Resource.DESERT]
            gave = None
            for give in sorted(non_desert, key=lambda r: -p.hand.get(r, 0)):
                if give == want:
                    continue
                ratio = game._get_trade_ratio(pid, give)
                if p.hand.get(give, 0) >= ratio + 1:
                    gave = (give, ratio)
                    break

            if gave is None:
                break

            give_res, give_count = gave
            r = game.maritime_trade(pid, give_res, give_count, want)
            if r.ok:
                events.append(f"P{pid} traded {give_count}×{give_res.value} → {want.value}")
            else:
                break

        return events

    def _build_deficit(self, game: CatanGame) -> Dict[Resource, int]:
        """Resources needed to complete the next planned build."""
        valid = game.get_valid_actions(self.pid)
        hand = game.players[self.pid].hand
        strategy = self._strategy(game)

        # Determine target build
        if strategy == "consolidate" and game.players[self.pid].num_settlements > 0:
            target_cost = _CITY_COST
        elif valid.get("settlement_spots") or game.players[self.pid].num_roads < 15:
            target_cost = _SETTLE_COST
        else:
            target_cost = _CITY_COST

        deficit = {r: max(0, n - hand.get(r, 0)) for r, n in target_cost.items()}
        return {r: d for r, d in deficit.items() if d > 0}

    # ── Scoring helpers ────────────────────────────────────────────────────────

    def _score_vertex(self, game: CatanGame, vid: int) -> float:
        """Production score: total roll probability across adjacent non-robber tiles."""
        score = 0.0
        for (q, r) in game.board.vertices[vid].adjacent_tiles:
            tile = game.board.tiles[(q, r)]
            if tile.resource == Resource.DESERT or tile.number is None:
                continue
            score += _ROLL_PROB.get(tile.number, 0)
        return score

    def _score_vertex_setup(self, game: CatanGame, vid: int) -> float:
        """Setup-phase vertex score: production value + resource diversity bonus."""
        base = self._score_vertex(game, vid)
        # Diversity: count how many new resource types this vertex adds
        my_resources = set()
        for v in game.board.vertices.values():
            if v.player == self.pid and v.building is not None:
                for (q, r) in v.adjacent_tiles:
                    t = game.board.tiles[(q, r)]
                    if t.resource != Resource.DESERT:
                        my_resources.add(t.resource)
        new_resources = set()
        for (q, r) in game.board.vertices[vid].adjacent_tiles:
            t = game.board.tiles[(q, r)]
            if t.resource != Resource.DESERT and t.resource not in my_resources:
                new_resources.add(t.resource)
        return base + 3.0 * len(new_resources)

    def _strategy(self, game: CatanGame) -> str:
        """consolidate if we have good ore+wheat production, else expand."""
        ore_wheat = 0.0
        for vid, v in game.board.vertices.items():
            if v.player != self.pid or v.building is None:
                continue
            mult = 2.0 if v.building == "city" else 1.0
            for (q, r) in v.adjacent_tiles:
                tile = game.board.tiles[(q, r)]
                if tile.resource in (Resource.ORE, Resource.WHEAT) and tile.number:
                    ore_wheat += _ROLL_PROB.get(tile.number, 0) * mult / 36.0
        me = game.players[self.pid]
        if ore_wheat > 0.08 and me.num_settlements >= 2:
            return "consolidate"
        return "expand"

    # ── Road direction helpers ─────────────────────────────────────────────────

    def _best_unoccupied_vertex(self, game: CatanGame) -> Optional[int]:
        """Highest-production unoccupied vertex (ignoring distance rule — just a direction)."""
        candidates = [
            vid for vid, v in game.board.vertices.items()
            if v.building is None
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda v: self._score_vertex(game, v))

    def _best_edge_toward(
        self, game: CatanGame, valid_eids: List[int], target_vid: int
    ) -> int:
        """From the valid road edges, pick the one whose far endpoint is closest to target_vid."""
        pid = self.pid
        player_vids = {
            vid for vid, v in game.board.vertices.items() if v.player == pid
        }

        def edge_score(eid: int) -> float:
            e = game.board.edges[eid]
            # "far" vertex — the one not already in player's network
            far = e.v2 if e.v1 in player_vids else e.v1
            dist = self._vertex_distance(game, far, target_vid)
            # Also value edges that lead toward high-production tiles
            prod = self._score_vertex(game, far)
            return -dist + prod * 0.01  # distance dominates

        return max(valid_eids, key=edge_score)

    @staticmethod
    def _vertex_distance(game: CatanGame, from_vid: int, to_vid: int) -> int:
        """BFS hop count between two vertices through the board edge graph."""
        if from_vid == to_vid:
            return 0
        visited = {from_vid}
        q: deque = deque([(from_vid, 0)])
        while q:
            vid, dist = q.popleft()
            for eid in game.board.vertices[vid].adjacent_edges:
                e = game.board.edges[eid]
                nb = e.v2 if e.v1 == vid else e.v1
                if nb == to_vid:
                    return dist + 1
                if nb not in visited:
                    visited.add(nb)
                    q.append((nb, dist + 1))
        return 999
