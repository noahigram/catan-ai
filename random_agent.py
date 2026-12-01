from __future__ import annotations

import random
from typing import Dict, List, Optional

from board import Resource
from game import CatanGame, Phase


class RandomAgent:
    """Plays entirely randomly — valid moves only, no strategy."""

    def __init__(self, pid: int, seed: Optional[int] = None) -> None:
        self.pid = pid
        self._rng = random.Random(seed)

    def act(self, game: CatanGame) -> List[str]:
        """Handle one logical action for the current game phase. Returns event strings."""
        phase = game.phase
        pid = self.pid

        if phase == Phase.ROLL_FOR_ORDER:
            if pid not in game._order_pending:
                return []
            r = game.roll_for_order(pid)
            return [f"P{pid} rolled {r.data['total']} for order"] if r.ok else []

        # All phases below require this player to be active (or be a discard participant)
        active = game.active_player
        if phase != Phase.DISCARD and (active is None or active.pid != pid):
            return []

        if phase == Phase.SETUP_SETTLEMENT:
            spots = game.board.get_valid_settlement_spots()
            vid = self._rng.choice(spots)
            r = game.place_initial_settlement(pid, vid)
            return [f"P{pid} placed settlement at V{vid}"] if r.ok else []

        if phase == Phase.SETUP_ROAD:
            roads = game.get_valid_actions(pid).get("place_initial_road", [])
            eid = self._rng.choice(roads)
            r = game.place_initial_road(pid, eid)
            return [f"P{pid} placed road at E{eid}"] if r.ok else []

        if phase == Phase.ROLL:
            r = game.roll_dice(pid)
            return [f"P{pid} rolled {r.data['total']}"] if r.ok else []

        if phase == Phase.DISCARD:
            if pid not in game._must_discard:
                return []
            count = game._must_discard[pid]
            resources = self._random_discard(game.players[pid].hand, count)
            r = game.discard(pid, resources)
            desc = ", ".join(f"{v}×{k.value}" for k, v in resources.items())
            return [f"P{pid} discarded {count} ({desc})"] if r.ok else []

        if phase == Phase.MOVE_ROBBER:
            valid = [pos for pos in game.board.tiles if pos != game.board.robber_tile]
            target = self._rng.choice(valid)
            r = game.move_robber(pid, *target)
            return [f"P{pid} moved robber to {target}"] if r.ok else []

        if phase == Phase.STEAL:
            targets = game._steal_targets
            if targets:
                target = self._rng.choice(targets)
                r = game.steal(pid, target)
                if r.ok:
                    return [f"P{pid} stole {r.data['stolen_resource']} from P{target}"]
            game.skip_steal(pid)
            return [f"P{pid} passed on steal"]

        if phase == Phase.ACTION:
            return self._take_actions(game)

        return []

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _make_trades(self, game: CatanGame) -> List[str]:
        """Trade excess resources (≥ ratio+1) for the most-needed ones, up to 4 trades."""
        events: List[str] = []
        pid = self.pid
        p = game.players[pid]
        non_desert = [r for r in Resource if r != Resource.DESERT]

        for _ in range(4):
            # What do we want most? Least-held resource
            want = min(non_desert, key=lambda r: p.hand.get(r, 0))
            if p.hand.get(want, 0) >= 2:
                break  # already have a reasonable supply of everything

            # Find something to give away (most-held resource with enough surplus)
            gave: Optional[tuple] = None
            for give in sorted(non_desert, key=lambda r: -p.hand.get(r, 0)):
                if give == want:
                    continue
                ratio = game._get_trade_ratio(pid, give)
                if p.hand.get(give, 0) >= ratio + 1:  # keep one spare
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

    def _random_discard(self, hand: Dict[Resource, int], count: int) -> Dict[Resource, int]:
        pool = [r for r, cnt in hand.items() for _ in range(cnt)]
        chosen = self._rng.sample(pool, count)
        result: Dict[Resource, int] = {}
        for r in chosen:
            result[r] = result.get(r, 0) + 1
        return result

    def _take_actions(self, game: CatanGame) -> List[str]:
        """Greedy priority: city > settlement > dev_card > road. Build until nothing is affordable."""
        events: List[str] = []
        events.extend(self._make_trades(game))

        for _ in range(12):
            valid = game.get_valid_actions(self.pid)
            acted = False

            # Always upgrade to city immediately if possible
            if valid.get("city_spots"):
                vid = self._rng.choice(valid["city_spots"])
                r = game.upgrade_to_city(self.pid, vid)
                if r.ok:
                    vp = game.players[self.pid].victory_points(game.board)
                    events.append(f"P{self.pid} upgraded city at V{vid} → {vp} VP")
                    acted = True

            # Build settlement if a spot exists
            elif valid.get("settlement_spots"):
                vid = self._rng.choice(valid["settlement_spots"])
                r = game.build_settlement(self.pid, vid)
                if r.ok:
                    vp = game.players[self.pid].victory_points(game.board)
                    events.append(f"P{self.pid} built settlement at V{vid} → {vp} VP")
                    acted = True

            # Buy a dev card occasionally (50% chance when affordable)
            elif valid.get("can_buy_dev_card") and self._rng.random() < 0.5:
                r = game.buy_dev_card(self.pid)
                if r.ok:
                    events.append(f"P{self.pid} bought dev card ({r.data['card']})")
                    acted = True

            # Build road only when nothing else is affordable (30% chance to avoid road spam)
            elif valid.get("road_spots") and self._rng.random() < 0.3:
                eid = self._rng.choice(valid["road_spots"])
                r = game.build_road(self.pid, eid)
                if r.ok:
                    events.append(f"P{self.pid} built road at E{eid}")
                    acted = True

            if not acted or game.phase == Phase.GAME_OVER:
                break

        if game.phase == Phase.ACTION:
            game.end_turn(self.pid)

        return events
