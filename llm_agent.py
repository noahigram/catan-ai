"""LLM-powered Catan agent using a local Ollama model."""
from __future__ import annotations

import json
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Tuple

from board import Resource
from game import CatanGame, Phase, DevCard


class OllamaAgent:
    """Drives a Catan player using an Ollama LLM for every decision."""

    _SYSTEM = (
        "You are playing Settlers of Catan. Your goal is to reach 10 victory points first. "
        "Respond ONLY with a single JSON object — no explanation, no markdown, no extra text."
    )

    def __init__(
        self,
        pid: int,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.pid = pid
        self.model = model
        self.base_url = base_url.rstrip("/")

    # ── Public interface (same as RandomAgent) ────────────────────────────────

    def act(self, game: CatanGame) -> List[str]:
        phase = game.phase
        pid = self.pid

        if phase == Phase.ROLL_FOR_ORDER:
            return self._auto_roll_for_order(game)

        if phase == Phase.ROLL:
            return self._auto_roll(game)

        if phase == Phase.SETUP_SETTLEMENT:
            if not (game.active_player and game.active_player.pid == pid):
                return []
            return self._llm_setup_settlement(game)

        if phase == Phase.SETUP_ROAD:
            if not (game.active_player and game.active_player.pid == pid):
                return []
            return self._llm_setup_road(game)

        if phase == Phase.DISCARD:
            if pid not in game._must_discard:
                return []
            return self._llm_discard(game)

        if phase == Phase.MOVE_ROBBER:
            if not (game.active_player and game.active_player.pid == pid):
                return []
            return self._llm_move_robber(game)

        if phase == Phase.STEAL:
            if not (game.active_player and game.active_player.pid == pid):
                return []
            return self._llm_steal(game)

        if phase == Phase.ACTION:
            if not (game.active_player and game.active_player.pid == pid):
                return []
            return self._llm_action_loop(game)

        return []

    # ── No-choice phases (automatic) ─────────────────────────────────────────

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

    # ── Setup phases ──────────────────────────────────────────────────────────

    def _llm_setup_settlement(self, game: CatanGame) -> List[str]:
        valid = game.get_valid_actions(self.pid)
        spots = valid.get("place_initial_settlement", [])
        if not spots:
            return []

        # Include tile info for each spot to help the LLM choose strategically
        spot_info = self._vertex_tile_info(game, spots)
        idx = game._setup_index
        user = (
            f"=== SETUP PHASE: placement {idx+1}/8 ===\n"
            f"Place your settlement. Choose a vertex from the list below.\n"
            f"Each entry shows (vertex_id: adjacent resources/numbers):\n"
            f"{spot_info}\n\n"
            f'Respond: {{"action": "place_initial_settlement", "params": {{"vertex_id": <id>}}}}'
        )
        resp = self._llm_call(user)
        vid = self._extract_int(resp, "vertex_id", spots)
        if vid is None:
            vid = spots[0]
        r = game.place_initial_settlement(self.pid, vid)
        return [f"P{self.pid} placed settlement at V{vid}"] if r.ok else []

    def _llm_setup_road(self, game: CatanGame) -> List[str]:
        valid = game.get_valid_actions(self.pid)
        edges = valid.get("place_initial_road", [])
        if not edges:
            return []
        user = (
            f"=== SETUP PHASE: place a road ===\n"
            f"Place a road adjacent to the settlement you just placed.\n"
            f"Valid edge IDs: {edges}\n\n"
            f'Respond: {{"action": "place_initial_road", "params": {{"edge_id": <id>}}}}'
        )
        resp = self._llm_call(user)
        eid = self._extract_int(resp, "edge_id", edges)
        if eid is None:
            eid = edges[0]
        r = game.place_initial_road(self.pid, eid)
        return [f"P{self.pid} placed road at E{eid}"] if r.ok else []

    # ── Discard ───────────────────────────────────────────────────────────────

    def _llm_discard(self, game: CatanGame) -> List[str]:
        count = game._must_discard[self.pid]
        p = game.players[self.pid]
        hand_str = self._hand_str(p.hand)
        user = (
            f"A 7 was rolled. You have {p.resource_count()} cards and must discard {count}.\n"
            f"Your hand: {hand_str}\n\n"
            f"Choose exactly {count} cards to discard.\n"
            f'Respond: {{"action": "discard", "params": {{"resources": {{"WOOD": 0, "BRICK": 0, ...}}}}}}\n'
            f"Only include resources you actually have. The values must sum to exactly {count}."
        )
        resp = self._llm_call(user)
        resources = self._parse_discard(resp, p.hand, count)
        r = game.discard(self.pid, resources)
        if r.ok:
            desc = ", ".join(f"{v}×{k.value}" for k, v in resources.items())
            return [f"P{self.pid} discarded {count} ({desc})"]
        # Fallback: discard from most-held resources
        resources = self._greedy_discard(p.hand, count)
        r = game.discard(self.pid, resources)
        return [f"P{self.pid} discarded {count} (fallback)"] if r.ok else []

    # ── Robber ────────────────────────────────────────────────────────────────

    def _llm_move_robber(self, game: CatanGame) -> List[str]:
        valid_tiles = [pos for pos in game.board.tiles if pos != game.board.robber_tile]
        tile_info = self._tile_summary(game, valid_tiles)
        current = game.board.robber_tile
        user = (
            f"Move the robber. Current position: {current} (must move away from it).\n"
            f"Available tiles (q,r — resource, number token, whose settlements touch it):\n"
            f"{tile_info}\n\n"
            f'Respond: {{"action": "move_robber", "params": {{"q": <q>, "r": <r>}}}}'
        )
        resp = self._llm_call(user)
        q, r = self._parse_qr(resp, valid_tiles)
        result = game.move_robber(self.pid, q, r)
        return [f"P{self.pid} moved robber to ({q},{r})"] if result.ok else []

    # ── Steal ─────────────────────────────────────────────────────────────────

    def _llm_steal(self, game: CatanGame) -> List[str]:
        targets = game._steal_targets
        if not targets:
            game.skip_steal(self.pid)
            return [f"P{self.pid} skipped steal (no targets)"]

        target_info = "  ".join(
            f"P{t}({game.players[t].color}, {game.players[t].resource_count()} cards)"
            for t in targets
        )
        user = (
            f"You may steal 1 card from a player on the robber hex, or skip.\n"
            f"Eligible targets: {target_info}\n\n"
            f'Respond: {{"action": "steal", "params": {{"target_pid": <pid>}}}}  '
            f'OR  {{"action": "skip_steal"}}'
        )
        resp = self._llm_call(user)
        action = (resp or {}).get("action", "steal")
        if action == "skip_steal":
            game.skip_steal(self.pid)
            return [f"P{self.pid} skipped steal"]
        target = self._extract_int(resp, "target_pid", targets)
        if target is None:
            target = max(targets, key=lambda t: game.players[t].resource_count())
        r = game.steal(self.pid, target)
        return [f"P{self.pid} stole {r.data['stolen_resource']} from P{target}"] if r.ok else []

    # ── Action phase loop ─────────────────────────────────────────────────────

    def _llm_action_loop(self, game: CatanGame) -> List[str]:
        events: List[str] = []
        for _ in range(12):
            valid = game.get_valid_actions(self.pid)

            # Nothing buildable → end turn immediately
            has_choices = any(valid.get(k) for k in (
                "settlement_spots", "city_spots", "road_spots",
                "can_buy_dev_card", "playable_dev_cards",
            ))
            if not has_choices:
                game.end_turn(self.pid)
                break

            user = self._build_action_prompt(game, valid)
            resp = self._llm_call(user)
            # Retry once if the response is clearly invalid
            if not self._is_valid_response(resp, valid):
                err = f"Invalid or missing action. Try again.\nPrevious response: {resp}\n\n{user}"
                resp = self._llm_call(err)

            event = self._execute_action(game, resp, valid)
            if event is not None:
                events.append(event)

            if game.phase != Phase.ACTION:
                break

        # Safety: ensure turn ends
        if game.phase == Phase.ACTION:
            game.end_turn(self.pid)
        return events

    def _build_action_prompt(self, game: CatanGame, valid: dict) -> str:
        state = game.get_state()
        me = next(p for p in state["players"] if p["pid"] == self.pid)
        others = [p for p in state["players"] if p["pid"] != self.pid]
        leader_vp = max(p["vp"] for p in others) if others else 0

        hand_str = self._hand_str(game.players[self.pid].hand)
        opp_lines = []
        for p in sorted(others, key=lambda x: -x["vp"]):
            flag = " ← LEADER" if p["vp"] == leader_vp and p["vp"] >= me["vp"] else ""
            opp_lines.append(f"  P{p['pid']} ({p['color']}): {p['vp']} VP, {p['hand_size']} cards{flag}")

        actions_lines = self._format_valid_actions(valid, game)

        return (
            f"=== YOUR STATE (P{self.pid}, {game.players[self.pid].color}) ===\n"
            f"VP: {me['vp']} | Hand: {hand_str} (total: {me['hand_size']})\n"
            f"Settlements: {me['num_settlements']}, Cities: {me['num_cities']}, Roads: {me['num_roads']}\n"
            f"\n=== OPPONENTS ===\n" + "\n".join(opp_lines) +
            f"\n\n=== VALID ACTIONS ===\n{actions_lines}\n\n"
            f"Respond with exactly one JSON action. "
            f'Examples:\n'
            f'  {{"action": "upgrade_to_city", "params": {{"vertex_id": 7}}}}\n'
            f'  {{"action": "maritime_trade", "params": {{"give": "WOOD", "give_count": 4, "want": "ORE"}}}}\n'
            f'  {{"action": "end_turn"}}'
        )

    def _format_valid_actions(self, valid: dict, game: CatanGame) -> str:
        lines = []
        if valid.get("city_spots"):
            lines.append(f"- upgrade_to_city    vertex_id ∈ {valid['city_spots']}")
        if valid.get("settlement_spots"):
            spots = valid["settlement_spots"]
            lines.append(f"- build_settlement   vertex_id ∈ {spots[:8]}{'...' if len(spots) > 8 else ''}")
        if valid.get("road_spots"):
            spots = valid["road_spots"]
            lines.append(f"- build_road         edge_id ∈ {spots[:8]}{'...' if len(spots) > 8 else ''}")
        if valid.get("can_buy_dev_card"):
            lines.append("- buy_dev_card")
        if valid.get("playable_dev_cards"):
            lines.append(f"- play_dev_card      card ∈ {valid['playable_dev_cards']}")
        if valid.get("trade_options"):
            p = game.players[self.pid]
            tradeable = [
                f"{r}×{ratio}→any"
                for r, ratio in valid["trade_options"].items()
                if p.hand.get(Resource[r], 0) >= ratio
            ]
            if tradeable:
                lines.append(f"- maritime_trade     {', '.join(tradeable)}")
        lines.append("- end_turn")
        return "\n".join(lines)

    def _execute_action(self, game: CatanGame, resp: Optional[dict], valid: dict) -> Optional[str]:
        if not resp:
            game.end_turn(self.pid)
            return None

        pid = self.pid
        action = resp.get("action", "end_turn")
        params = resp.get("params", {})

        if action == "upgrade_to_city":
            vid = self._extract_int(resp, "vertex_id", valid.get("city_spots", []))
            if vid is not None:
                r = game.upgrade_to_city(pid, vid)
                if r.ok:
                    return f"P{pid} upgraded city at V{vid} → {game.players[pid].victory_points(game.board)} VP"

        elif action == "build_settlement":
            vid = self._extract_int(resp, "vertex_id", valid.get("settlement_spots", []))
            if vid is not None:
                r = game.build_settlement(pid, vid)
                if r.ok:
                    return f"P{pid} built settlement at V{vid} → {game.players[pid].victory_points(game.board)} VP"

        elif action == "build_road":
            eid = self._extract_int(resp, "edge_id", valid.get("road_spots", []))
            if eid is not None:
                r = game.build_road(pid, eid)
                if r.ok:
                    return f"P{pid} built road at E{eid}"

        elif action == "buy_dev_card":
            if valid.get("can_buy_dev_card"):
                r = game.buy_dev_card(pid)
                if r.ok:
                    return f"P{pid} bought dev card ({r.data['card']})"

        elif action == "play_dev_card":
            card_name = params.get("card", "")
            try:
                card = DevCard(card_name)
                if card.value in valid.get("playable_dev_cards", []):
                    r = game.play_dev_card(pid, card)
                    if r.ok:
                        return f"P{pid} played {card_name}"
            except ValueError:
                pass

        elif action == "maritime_trade":
            give = params.get("give", "")
            want = params.get("want", "")
            give_count = params.get("give_count", 4)
            try:
                give_res = Resource[give]
                want_res = Resource[want]
                r = game.maritime_trade(pid, give_res, int(give_count), want_res)
                if r.ok:
                    return f"P{pid} traded {give_count}×{give} → {want}"
            except (KeyError, ValueError):
                pass

        elif action == "end_turn":
            game.end_turn(pid)
            return None

        # Unrecognised or failed action → end turn
        game.end_turn(pid)
        return None

    # ── LLM call ─────────────────────────────────────────────────────────────

    def _llm_call(self, user: str) -> Optional[dict]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._SYSTEM},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": "json",
        }
        try:
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read())
                content = body["message"]["content"]
                return json.loads(content)
        except Exception as e:
            print(f"  [OllamaAgent P{self.pid}] LLM call failed: {e}")
            return None

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _hand_str(hand: Dict[Resource, int]) -> str:
        parts = [f"{r.name}×{c}" for r, c in hand.items() if c > 0]
        return ", ".join(parts) if parts else "empty"

    def _vertex_tile_info(self, game: CatanGame, vids: List[int]) -> str:
        lines = []
        for vid in vids[:20]:  # cap to avoid huge prompts
            v = game.board.vertices[vid]
            tile_descs = []
            for (q, r) in v.adjacent_tiles:
                t = game.board.tiles[(q, r)]
                num = t.number if t.number else "—"
                tile_descs.append(f"{t.resource.value}/{num}")
            lines.append(f"  {vid}: [{', '.join(tile_descs)}]")
        if len(vids) > 20:
            lines.append(f"  ... and {len(vids)-20} more")
        return "\n".join(lines)

    def _tile_summary(self, game: CatanGame, tiles: List[Tuple[int, int]]) -> str:
        lines = []
        for (q, r) in tiles:
            t = game.board.tiles[(q, r)]
            owners = set()
            for vid in game.board._tile_vertex_ids(q, r):
                v = game.board.vertices[vid]
                if v.player is not None:
                    owners.add(f"P{v.player}")
            owner_str = f" [players: {','.join(sorted(owners))}]" if owners else ""
            num = t.number if t.number else "—"
            lines.append(f"  ({q},{r}): {t.resource.value}/{num}{owner_str}")
        return "\n".join(lines)

    @staticmethod
    def _extract_int(resp: Optional[dict], key: str, valid: List[int]) -> Optional[int]:
        if not resp:
            return None
        params = resp.get("params", resp)
        val = params.get(key)
        if val is None:
            return None
        try:
            val = int(val)
            return val if val in valid else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _parse_qr(resp: Optional[dict], valid: List[Tuple[int, int]]) -> Tuple[int, int]:
        if resp:
            params = resp.get("params", resp)
            try:
                q = int(params.get("q", 999))
                r = int(params.get("r", 999))
                if (q, r) in valid:
                    return (q, r)
            except (TypeError, ValueError):
                pass
        return valid[0]

    def _parse_discard(
        self,
        resp: Optional[dict],
        hand: Dict[Resource, int],
        count: int,
    ) -> Dict[Resource, int]:
        if resp:
            params = resp.get("params", {})
            raw = params.get("resources", {})
            try:
                result = {Resource[k]: int(v) for k, v in raw.items() if int(v) > 0}
                # Validate: sum correct, player has the cards
                if (
                    sum(result.values()) == count
                    and all(hand.get(r, 0) >= amt for r, amt in result.items())
                ):
                    return result
            except (KeyError, ValueError, TypeError):
                pass
        return self._greedy_discard(hand, count)

    @staticmethod
    def _greedy_discard(hand: Dict[Resource, int], count: int) -> Dict[Resource, int]:
        pool = sorted(
            [(r, c) for r, c in hand.items() if c > 0],
            key=lambda x: -x[1],
        )
        result: Dict[Resource, int] = {}
        remaining = count
        for r, c in pool:
            take = min(c, remaining)
            if take:
                result[r] = take
                remaining -= take
            if remaining == 0:
                break
        return result

    @staticmethod
    def _is_valid_response(resp: Optional[dict], valid: dict) -> bool:
        if not resp or "action" not in resp:
            return False
        action = resp["action"]
        known = {
            "upgrade_to_city", "build_settlement", "build_road",
            "buy_dev_card", "play_dev_card", "maritime_trade",
            "end_turn",
        }
        return action in known
