"""Run a full 4-player Catan simulation and open an interactive replay in the browser."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import webbrowser
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from random_agent import RandomAgent
from game import CatanGame, Phase


@dataclass
class Frame:
    description: str
    buildings: Dict[str, dict]   # str(vid) -> {"building": str, "player": int}
    roads: Dict[str, int]         # str(eid) -> player
    robber: List[int]             # [q, r]
    players: List[dict]
    active_player: Optional[int]
    phase: str
    turn: int
    log: str                      # newline-separated, last 25 lines


def _snap(game: CatanGame, desc: str, turn: int, log: List[str]) -> Frame:
    buildings = {
        str(vid): {"building": v.building, "player": v.player}
        for vid, v in game.board.vertices.items()
        if v.building is not None
    }
    roads = {
        str(eid): e.player
        for eid, e in game.board.edges.items()
        if e.road
    }
    robber = list(game.board.robber_tile) if game.board.robber_tile else [0, 0]
    ap = game.active_player
    state = game.get_state()
    return Frame(
        description=desc,
        buildings=buildings,
        roads=roads,
        robber=robber,
        players=state["players"],
        active_player=ap.pid if ap else None,
        phase=game.phase.name,
        turn=turn,
        log="\n".join(log[-25:]),
    )


def run_game(seed: int = 42, model: Optional[str] = None) -> Tuple[CatanGame, List[Frame]]:
    game = CatanGame(seed=seed)
    if model:
        from llm_agent import OllamaAgent
        agents = [OllamaAgent(pid=i, model=model) for i in range(4)]
        print(f"  Using LLM agents: {model}")
    else:
        agents = [RandomAgent(pid=i, seed=seed * 17 + i * 31) for i in range(4)]
    frames: List[Frame] = []
    log: List[str] = []
    turn = 0

    def snap(desc: str) -> None:
        log.append(desc)
        frames.append(_snap(game, desc, turn, log))

    # ── Roll for order ────────────────────────────────────────────────────────
    while game.phase == Phase.ROLL_FOR_ORDER:
        for pid in list(game._order_pending):
            for e in agents[pid].act(game):
                log.append(e)
    order_str = " → ".join(f"P{p}" for p in game._turn_order)
    snap(f"Turn order: {order_str}")

    # ── Snake-draft setup ─────────────────────────────────────────────────────
    while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        if game.active_player:
            for e in agents[game.active_player.pid].act(game):
                snap(e)

    # Grant second-settlement resources (already done inside game.py)
    setup_summary = "  ".join(
        f"P{p.pid}:{p.resource_count()}cards" for p in game.players
    )
    snap(f"Setup done — resources: {setup_summary}")

    # ── Main game loop ────────────────────────────────────────────────────────
    MAX_STEPS = 3000
    steps = 0

    while game.phase != Phase.GAME_OVER and steps < MAX_STEPS:
        steps += 1
        phase = game.phase

        if phase == Phase.ROLL:
            turn += 1
            if turn % 5 == 0 or model:
                vps = " ".join(f"P{p.pid}:{p.victory_points(game.board)}VP" for p in game.players)
                print(f"  Turn {turn}  [{vps}]", flush=True)
            pid = game.active_player.pid
            for e in agents[pid].act(game):
                snap(e)

        elif phase == Phase.DISCARD:
            for dp in list(game._must_discard.keys()):
                for e in agents[dp].act(game):
                    snap(e)

        elif phase in (Phase.MOVE_ROBBER, Phase.STEAL):
            pid = game.active_player.pid
            for e in agents[pid].act(game):
                snap(e)

        elif phase == Phase.ACTION:
            pid = game.active_player.pid
            for e in agents[pid].act(game):
                snap(e)
            # Capture end-of-turn VP snapshot
            if game.phase == Phase.ROLL:  # end_turn was called
                vps = "  ".join(
                    f"P{p.pid}:{p.victory_points(game.board)}VP" for p in game.players
                )
                snap(f"T{turn} end  [{vps}]")

    # ── Game over ──────────────────────────────────────────────────────────────
    if game.phase == Phase.GAME_OVER and game.winner:
        w = game.winner
        snap(f"🏆 P{w.pid} ({w.color}) WINS with {w.victory_points(game.board)} VP in {turn} turns!")
    else:
        leader = max(game.players, key=lambda p: p.victory_points(game.board))
        snap(f"Turn limit reached — P{leader.pid} leads with {leader.victory_points(game.board)} VP")

    return game, frames


def _waiting_html(seed: int, model: Optional[str]) -> str:
    agent_desc = f"LLM ({model})" if model else "random agents"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="4">
<style>
  body{{background:#0d0d0d;color:#eee;font-family:Arial,sans-serif;
       display:flex;align-items:center;justify-content:center;height:100vh;margin:0}}
  .box{{text-align:center;max-width:420px}}
  h2{{color:#FFD700;margin-bottom:12px}}
  .dot{{display:inline-block;animation:pulse 1.2s infinite}}
  @keyframes pulse{{0%,100%{{opacity:.2}}50%{{opacity:1}}}}
</style>
</head><body><div class="box">
<h2>Catan Simulation Running</h2>
<p>Seed: <b>{seed}</b> &nbsp;|&nbsp; Agents: <b>{agent_desc}</b></p>
<p style="color:#aaa;font-size:13px">
  {"Each LLM decision takes a few seconds — the replay will appear here automatically when the game finishes." if model else "Simulating&hellip;"}
</p>
<p style="font-size:28px"><span class="dot" style="animation-delay:0s">●</span>
<span class="dot" style="animation-delay:.4s">●</span>
<span class="dot" style="animation-delay:.8s">●</span></p>
<p style="color:#555;font-size:11px">This page auto-refreshes every 4 seconds.</p>
</div></body></html>"""


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    model = sys.argv[2] if len(sys.argv) > 2 else None

    # Open browser immediately with a waiting page; it auto-refreshes every 4s.
    # When simulation finishes, the same file is overwritten with the full replay.
    fd, html_path = tempfile.mkstemp(suffix=".html", prefix="catan_sim_")
    os.close(fd)
    with open(html_path, "w") as f:
        f.write(_waiting_html(seed, model))
    webbrowser.open(f"file://{html_path}")
    print(f"Browser opened → {html_path}")

    agent_label = f"LLM:{model}" if model else "random"
    print(f"Simulating (seed={seed}, agents={agent_label})...")
    game, frames = run_game(seed=seed, model=model)

    print(f"  {len(frames)} frames  |  {frames[-1].turn} turns")
    if game.winner:
        w = game.winner
        print(f"  Winner: P{w.pid} ({w.color}) with {w.victory_points(game.board)} VP")
    else:
        leader = max(game.players, key=lambda p: p.victory_points(game.board))
        print(f"  No winner — P{leader.pid} leads with {leader.victory_points(game.board)} VP")

    from gui import build_replay_html
    with open(html_path, "w") as f:
        f.write(build_replay_html(game.board, frames))
    print("Replay ready — check your browser!")
