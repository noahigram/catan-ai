"""RLAgent — same act(game) interface as RandomAgent, driven by a CatanPolicy network."""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import torch

from board import Resource
from game import CatanGame, Phase, DevCard
from rl_policy import (
    CatanPolicy, ACTION_TYPES,
    extract_features, build_action_mask,
    best_vertex, best_edge, best_trade_want,
    _ROLL_PROB,
)


class RLAgent:
    """Actor-critic Catan player.  Set training=False for greedy eval."""

    def __init__(
        self,
        pid: int,
        policy: CatanPolicy,
        training: bool = True,
        gamma: float = 0.99,
    ) -> None:
        self.pid = pid
        self.policy = policy
        self.training = training
        self.gamma = gamma
        # Episode buffer — cleared after finish_episode()
        self._log_probs: List[torch.Tensor] = []
        self._values: List[torch.Tensor] = []
        self._rewards: List[float] = []
        self._last_vp: int = 0

    # ── Public interface ──────────────────────────────────────────────────────

    def act(self, game: CatanGame) -> List[str]:
        """Handle whatever phase is current for this player. Returns event strings."""
        phase = game.phase
        pid = self.pid

        if phase == Phase.ROLL_FOR_ORDER:
            return self._auto_roll_for_order(game)

        if phase == Phase.ROLL:
            return self._auto_roll(game)

        active = game.active_player
        if phase not in (Phase.DISCARD,) and (active is None or active.pid != pid):
            return []

        if phase == Phase.SETUP_SETTLEMENT:
            return self._heuristic_setup_settlement(game)

        if phase == Phase.SETUP_ROAD:
            return self._heuristic_setup_road(game)

        if phase == Phase.DISCARD:
            if pid not in game._must_discard:
                return []
            return self._heuristic_discard(game)

        if phase == Phase.MOVE_ROBBER:
            return self._heuristic_move_robber(game)

        if phase == Phase.STEAL:
            return self._heuristic_steal(game)

        if phase == Phase.ACTION:
            return self._policy_action_loop(game)

        return []

    def record_step_reward(self, game: CatanGame) -> None:
        """Call after each action step to append VP-shaping reward."""
        current_vp = game.players[self.pid].victory_points(game.board)
        delta = current_vp - self._last_vp
        if self._rewards:
            self._rewards[-1] += 0.05 * delta
        self._last_vp = current_vp

    def finish_episode(self, won: bool) -> Tuple[
        List[torch.Tensor], List[torch.Tensor], List[float]
    ]:
        """Append final reward, return buffers, then clear them."""
        final = 1.0 if won else -0.1
        if self._rewards:
            self._rewards[-1] += final
        else:
            self._rewards.append(final)
        out = (list(self._log_probs), list(self._values), list(self._rewards))
        self._log_probs.clear()
        self._values.clear()
        self._rewards.clear()
        self._last_vp = 0
        return out

    # ── Automatic phases (no choice) ──────────────────────────────────────────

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

    # ── Heuristic phases ──────────────────────────────────────────────────────

    def _heuristic_setup_settlement(self, game: CatanGame) -> List[str]:
        spots = game.get_valid_actions(self.pid).get("place_initial_settlement", [])
        if not spots:
            return []
        vid = best_vertex(game, spots)
        r = game.place_initial_settlement(self.pid, vid)
        return [f"P{self.pid} placed settlement at V{vid}"] if r.ok else []

    def _heuristic_setup_road(self, game: CatanGame) -> List[str]:
        edges = game.get_valid_actions(self.pid).get("place_initial_road", [])
        if not edges:
            return []
        eid = best_edge(game, edges, self.pid)
        r = game.place_initial_road(self.pid, eid)
        return [f"P{self.pid} placed road at E{eid}"] if r.ok else []

    def _heuristic_discard(self, game: CatanGame) -> List[str]:
        count = game._must_discard[self.pid]
        hand = game.players[self.pid].hand
        # Discard most-held resources first (keep scarce ones)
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
        res = game.discard(self.pid, result)
        return [f"P{self.pid} discarded {count}"] if res.ok else []

    def _heuristic_move_robber(self, game: CatanGame) -> List[str]:
        """Block the highest-VP opponent's most productive tile."""
        pid = self.pid
        others = [p for p in game.players if p.pid != pid]
        leader = max(others, key=lambda p: p.victory_points(game.board))
        valid = [pos for pos in game.board.tiles if pos != game.board.robber_tile]

        # Find the leader's tile with the most production value
        best_pos = valid[0]
        best_score = -1.0
        for pos in valid:
            tile = game.board.tiles[pos]
            if tile.number is None:
                continue
            # Check if leader has a settlement touching this tile
            touches_leader = any(
                game.board.vertices[vid].player == leader.pid
                for vid in game.board._tile_vertex_ids(*pos)
            )
            if touches_leader:
                score = _ROLL_PROB.get(tile.number, 0)
                if score > best_score:
                    best_score = score
                    best_pos = pos

        r = game.move_robber(pid, *best_pos)
        return [f"P{pid} moved robber to {best_pos}"] if r.ok else []

    def _heuristic_steal(self, game: CatanGame) -> List[str]:
        targets = game._steal_targets
        if not targets:
            game.skip_steal(self.pid)
            return [f"P{self.pid} skipped steal"]
        target = max(targets, key=lambda t: game.players[t].resource_count())
        r = game.steal(self.pid, target)
        return [f"P{self.pid} stole from P{target}"] if r.ok else []

    # ── Policy-driven ACTION phase ────────────────────────────────────────────

    def _policy_action_loop(self, game: CatanGame) -> List[str]:
        events: List[str] = []
        for _ in range(12):
            if game.phase != Phase.ACTION:
                break
            valid = game.get_valid_actions(self.pid)
            mask = build_action_mask(valid, game, self.pid)

            # If nothing meaningful is available, end turn
            meaningful = mask.clone()
            meaningful[0] = False  # exclude end_turn from "meaningful"
            if not meaningful.any():
                game.end_turn(self.pid)
                break

            feats = extract_features(game, self.pid)

            with torch.no_grad() if not self.training else torch.enable_grad():
                log_probs, value = self.policy(feats, mask)

            if self.training:
                dist = torch.distributions.Categorical(logits=log_probs)
                action_idx = dist.sample().item()
                if self.training:
                    self._log_probs.append(log_probs[action_idx])
                    self._values.append(value)
                    self._rewards.append(0.0)  # step reward; shaping added later
            else:
                action_idx = log_probs.argmax().item()

            action_name = ACTION_TYPES[action_idx]
            event = self._execute_action(game, action_name, valid)
            if event:
                events.append(event)

            if game.phase != Phase.ACTION:
                break

        if game.phase == Phase.ACTION:
            game.end_turn(self.pid)
        return events

    def _execute_action(self, game: CatanGame, action: str, valid: dict) -> Optional[str]:
        pid = self.pid
        vp_before = game.players[pid].victory_points(game.board)

        if action == "end_turn":
            game.end_turn(pid)
            return None

        if action == "play_knight" and "knight" in valid.get("playable_dev_cards", []):
            r = game.play_dev_card(pid, DevCard.KNIGHT)
            if r.ok:
                return f"P{pid} played Knight"
            # Knight changes phase to MOVE_ROBBER — caller detects phase change

        elif action == "buy_dev_card" and valid.get("can_buy_dev_card"):
            r = game.buy_dev_card(pid)
            if r.ok:
                return f"P{pid} bought dev card ({r.data['card']})"

        elif action == "upgrade_city" and valid.get("city_spots"):
            vid = best_vertex(game, valid["city_spots"])
            r = game.upgrade_to_city(pid, vid)
            if r.ok:
                vp = game.players[pid].victory_points(game.board)
                return f"P{pid} upgraded city at V{vid} → {vp} VP"

        elif action == "build_settlement" and valid.get("settlement_spots"):
            vid = best_vertex(game, valid["settlement_spots"])
            r = game.build_settlement(pid, vid)
            if r.ok:
                vp = game.players[pid].victory_points(game.board)
                return f"P{pid} built settlement at V{vid} → {vp} VP"

        elif action == "build_road" and valid.get("road_spots"):
            eid = best_edge(game, valid["road_spots"], pid)
            r = game.build_road(pid, eid)
            if r.ok:
                return f"P{pid} built road at E{eid}"

        elif action.startswith("trade_"):
            res_name = action[len("trade_"):].upper()
            try:
                give_res = Resource[res_name]
            except KeyError:
                game.end_turn(pid); return None
            ratio = valid.get("trade_options", {}).get(res_name, 5)
            if game.players[pid].hand.get(give_res, 0) >= ratio:
                want = best_trade_want(game, pid)
                if want != give_res:
                    r = game.maritime_trade(pid, give_res, ratio, want)
                    if r.ok:
                        return f"P{pid} traded {ratio}×{res_name} → {want.value}"
            # Trade not feasible → fall through to end_turn
            game.end_turn(pid)
            return None

        else:
            # Chosen action not available: end turn
            game.end_turn(pid)

        return None
