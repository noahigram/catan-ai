"""Live Catan simulation — HTTP server with SSE pushing frames to the browser in real time."""
from __future__ import annotations

import json
import sys
import threading
import time
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional

from board import Resource
from game import CatanGame, Phase
from simulate import Frame, _snap


# ── Shared state ──────────────────────────────────────────────────────────────

class GameState:
    """Thread-safe frame store shared between simulation thread and HTTP threads."""

    def __init__(self) -> None:
        self.frames: List[Frame] = []
        self._lock = threading.Lock()
        self.new_frame = threading.Condition(self._lock)
        self.game_over = False
        self.paused = False
        self.pause_cond = threading.Condition()

    def push(self, frame: Frame) -> None:
        with self.new_frame:
            self.frames.append(frame)
            self.new_frame.notify_all()

    def finish(self) -> None:
        with self.new_frame:
            self.game_over = True
            self.new_frame.notify_all()

    def toggle_pause(self) -> bool:
        with self.pause_cond:
            self.paused = not self.paused
            self.pause_cond.notify_all()
        return self.paused


# ── Simulation thread ─────────────────────────────────────────────────────────

class _Stopped(Exception):
    pass


def run_simulation(
    game: CatanGame,
    agents: list,
    state: GameState,
    delay: float,
    stop_event: threading.Event,
) -> None:
    """Drive the game loop, pushing a Frame into state after every significant event."""
    log: List[str] = []
    turn = 0

    def snap(desc: str) -> None:
        log.append(desc)
        state.push(_snap(game, desc, turn, log))
        if delay > 0:
            time.sleep(delay)
        with state.pause_cond:
            while state.paused and not stop_event.is_set():
                state.pause_cond.wait(timeout=0.5)
        if stop_event.is_set():
            raise _Stopped

    try:
        # Roll for order (no display — no meaningful choice)
        while game.phase == Phase.ROLL_FOR_ORDER:
            for pid in list(game._order_pending):
                for e in agents[pid].act(game):
                    log.append(e)
        snap("Turn order: " + " → ".join(f"P{p}" for p in game._turn_order))

        # Snake-draft setup
        while game.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            if game.active_player:
                for e in agents[game.active_player.pid].act(game):
                    snap(e)
        snap("Setup done — " + "  ".join(
            f"P{p.pid}:{p.resource_count()}cards" for p in game.players
        ))

        # Main game loop
        MAX_STEPS = 3000
        steps = 0
        while game.phase != Phase.GAME_OVER and steps < MAX_STEPS:
            steps += 1
            phase = game.phase

            if phase == Phase.ROLL:
                turn += 1
                print(
                    f"  Turn {turn}  " +
                    " ".join(f"P{p.pid}:{p.victory_points(game.board)}VP"
                             for p in game.players),
                    flush=True,
                )
                for e in agents[game.active_player.pid].act(game):
                    snap(e)

            elif phase == Phase.DISCARD:
                for dp in list(game._must_discard.keys()):
                    for e in agents[dp].act(game):
                        snap(e)

            elif phase in (Phase.MOVE_ROBBER, Phase.STEAL):
                for e in agents[game.active_player.pid].act(game):
                    snap(e)

            elif phase == Phase.ACTION:
                pid = game.active_player.pid
                for e in agents[pid].act(game):
                    snap(e)
                if game.phase == Phase.ROLL:
                    snap("T{} end  [{}]".format(
                        turn,
                        "  ".join(f"P{p.pid}:{p.victory_points(game.board)}VP"
                                  for p in game.players),
                    ))

        # Game over
        if game.phase == Phase.GAME_OVER and game.winner:
            w = game.winner
            snap(f"🏆 P{w.pid} ({w.color}) WINS with {w.victory_points(game.board)} VP in {turn} turns!")
        else:
            leader = max(game.players, key=lambda p: p.victory_points(game.board))
            snap(f"Turn limit — P{leader.pid} leads with {leader.victory_points(game.board)} VP")

    except _Stopped:
        pass

    state.finish()


# ── HTTP handler ──────────────────────────────────────────────────────────────

class CatanLiveHandler(BaseHTTPRequestHandler):
    state: GameState = None   # set in main() before server starts
    html_bytes: bytes = None  # pre-rendered page, set in main()

    def log_message(self, fmt, *args):
        pass  # suppress per-request noise

    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", self.__class__.html_bytes)
        elif self.path == "/events":
            self._serve_sse()
        elif self.path == "/status":
            st = self.__class__.state
            body = json.dumps({
                "frame_count": len(st.frames),
                "game_over": st.game_over,
                "paused": st.paused,
                "turn": st.frames[-1].turn if st.frames else 0,
                "phase": st.frames[-1].phase if st.frames else "—",
            }).encode()
            self._send(200, "application/json", body)
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        if self.path == "/pause":
            paused = self.__class__.state.toggle_pause()
            self._send(200, "application/json",
                       json.dumps({"paused": paused}).encode())
        else:
            self._send(404, "text/plain", b"Not found")

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sent = 0
        state = self.__class__.state

        try:
            while True:
                frame_to_send: Optional[Frame] = None
                game_over = False

                with state.new_frame:
                    if sent < len(state.frames):
                        frame_to_send = state.frames[sent]
                        sent += 1
                    elif state.game_over:
                        game_over = True
                    else:
                        state.new_frame.wait(timeout=2)
                        if sent < len(state.frames):
                            frame_to_send = state.frames[sent]
                            sent += 1
                        elif state.game_over:
                            game_over = True

                if frame_to_send is not None:
                    data = json.dumps(asdict(frame_to_send), separators=(",", ":"))
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                elif game_over:
                    self.wfile.write(b"event: gameover\ndata: {}\n\n")
                    self.wfile.flush()
                    break
                else:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()

        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


# ── HTML builder ──────────────────────────────────────────────────────────────

def build_live_html(board, seed: int, model: Optional[str]) -> str:
    from gui import (
        _board_js_data, render_board_replay,
        PLAYER_COLORS, PLAYER_NAMES, SVG_W, SVG_H,
    )

    board_data_js = _board_js_data(board)
    board_svg = render_board_replay(board)
    agent_desc = f"LLM — {model}" if model else "Random agents"
    colors_js = json.dumps(PLAYER_COLORS)

    player_panels = "".join(
        f'<div id="player-{i}" class="panel" '
        f'style="background:rgba({r},{g},{b},0.15);border-color:rgba({r},{g},{b},0.3)">'
        f'<div class="p-header">'
        f'<span class="p-name" style="color:{PLAYER_COLORS[i]}">P{i} · {PLAYER_NAMES[i]}</span>'
        f'<span class="p-vp" style="color:{PLAYER_COLORS[i]}">0 VP</span></div>'
        f'<div class="p-hand"></div>'
        f'<div class="p-builds">⬡0 ◉0 ─0 🃏0</div>'
        f'</div>'
        for i, (r, g, b) in enumerate([
            (231, 76, 60), (52, 152, 219), (230, 126, 34), (189, 195, 199)
        ])
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Catan Live — {agent_desc}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#0d0d0d;color:#eee;font-family:Arial,sans-serif;overflow-x:hidden}}
#wrap{{display:flex;align-items:flex-start;gap:12px;padding:10px;max-width:1160px;margin:0 auto}}
#board-col{{flex:0 0 {SVG_W}px;display:flex;flex-direction:column;gap:6px}}
#top-bar{{display:flex;align-items:center;gap:10px;padding:6px 4px;
          background:#1a1a1a;border-radius:6px;flex-wrap:wrap}}
#top-bar h1{{font-size:13px;color:#aaa;margin-right:auto}}
#phase-badge{{font-size:11px;padding:3px 8px;background:#333;border-radius:10px;color:#ccc}}
#frame-info{{font-size:11px;color:#666}}
.conn-dot{{width:10px;height:10px;border-radius:50%;flex-shrink:0}}
.dot-connecting{{background:#888;animation:pulse 1s infinite}}
.dot-live{{background:#2ecc71}}
.dot-done{{background:#3498db}}
.dot-error{{background:#e74c3c}}
@keyframes pulse{{0%,100%{{opacity:.3}}50%{{opacity:1}}}}
#thinking{{display:none;align-items:center;gap:6px;font-size:12px;color:#FFD700;
           padding:4px 8px;background:rgba(255,215,0,.1);border-radius:6px}}
.think-spin{{animation:spin .8s linear infinite;display:inline-block}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}
#pause-btn{{background:#333;color:#eee;border:none;border-radius:4px;
            padding:4px 10px;cursor:pointer;font-size:12px}}
#pause-btn:hover{{background:#555}}
#event-box{{background:#1a1a1a;border-radius:6px;padding:8px;font-size:13px;
            line-height:1.4;min-height:40px;color:#FFD700}}
#sidebar{{flex:1;display:flex;flex-direction:column;gap:8px;min-width:200px}}
.panel{{border-radius:8px;padding:10px;border:2px solid transparent;transition:border-color .2s}}
.panel.active{{border-color:#FFD700!important}}
.p-header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.p-name{{font-weight:bold;font-size:14px}}
.p-vp{{font-size:20px;font-weight:bold}}
.p-hand{{display:flex;flex-wrap:wrap;gap:4px;margin:4px 0}}
.chip{{padding:2px 6px;border-radius:10px;font-size:11px;font-weight:bold;color:#111}}
.p-builds{{font-size:11px;color:#bbb;margin-top:4px}}
#log-box{{background:#111;border-radius:6px;padding:8px;font-size:11px;
          font-family:monospace;color:#888;white-space:pre-line;
          max-height:260px;overflow-y:auto}}
</style>
</head>
<body>
<div id="wrap">
  <div id="board-col">
    <div id="top-bar">
      <span class="conn-dot dot-connecting" id="conn-dot"></span>
      <h1>Catan Live &nbsp;·&nbsp; {agent_desc} &nbsp;·&nbsp; seed {seed}</h1>
      <span id="thinking"><span class="think-spin">⟳</span> Thinking…</span>
      <span id="phase-badge">—</span>
      <span id="frame-info">0 frames</span>
      <button id="pause-btn">⏸ Pause</button>
    </div>
    <svg width="{SVG_W}" height="{SVG_H}" xmlns="http://www.w3.org/2000/svg">
{board_svg}
    </svg>
    <div id="event-box">Connecting…</div>
  </div>
  <div id="sidebar">
{player_panels}
    <div id="log-box"></div>
  </div>
</div>
<script>
{board_data_js}
const COLORS = {colors_js};
const RES_COLORS = {{WOOD:'#2D6A2D',BRICK:'#B84C2C',SHEEP:'#78C850',WHEAT:'#F0C040',ORE:'#8090A0'}};
const NS = 'http://www.w3.org/2000/svg';
let frameCount = 0;
let lastEventMs = Date.now();
let paused = false;

function mksvg(tag, attrs) {{
  const el = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}}

function makeSettlement(cx, cy, color) {{
  const g = document.createElementNS(NS, 'g');
  g.appendChild(mksvg('polygon', {{
    points: `${{cx-9}},${{cy+8}} ${{cx+9}},${{cy+8}} ${{cx+9}},${{cy-3}} ${{cx+12}},${{cy-3}} ${{cx}},${{cy-17}} ${{cx-12}},${{cy-3}} ${{cx-9}},${{cy-3}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  g.appendChild(mksvg('rect', {{x: cx-3, y: cy+2, width: 6, height: 6,
    fill: 'rgba(0,0,0,0.4)', 'stroke-width': 0}}));
  return g;
}}

function makeCity(cx, cy, color) {{
  const g = document.createElementNS(NS, 'g');
  g.appendChild(mksvg('rect', {{x: cx-15, y: cy, width: 12, height: 8,
    fill: color, stroke: '#111', 'stroke-width': 1.5}}));
  g.appendChild(mksvg('polygon', {{
    points: `${{cx-18}},${{cy}} ${{cx-2}},${{cy}} ${{cx-9}},${{cy-11}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  g.appendChild(mksvg('rect', {{x: cx-3, y: cy-5, width: 15, height: 13,
    fill: color, stroke: '#111', 'stroke-width': 1.5}}));
  g.appendChild(mksvg('polygon', {{
    points: `${{cx-6}},${{cy-5}} ${{cx+14}},${{cy-5}} ${{cx+5}},${{cy-18}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  g.appendChild(mksvg('polygon', {{
    points: `${{cx+6}},${{cy-25}} ${{cx+10}},${{cy-19}} ${{cx+10}},${{cy-11}} ${{cx+6}},${{cy-17}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  g.appendChild(mksvg('rect', {{x: cx-12, y: cy+2, width: 5, height: 6,
    fill: 'rgba(0,0,0,0.4)', 'stroke-width': 0}}));
  g.appendChild(mksvg('rect', {{x: cx+2, y: cy+2, width: 6, height: 6,
    fill: 'rgba(0,0,0,0.4)', 'stroke-width': 0}}));
  return g;
}}

function renderFrame(f) {{
  // Roads
  const rl = document.getElementById('roads-layer');
  rl.innerHTML = '';
  for (const [eid, player] of Object.entries(f.roads)) {{
    const e = EDGES[eid]; if (!e) continue;
    rl.appendChild(mksvg('line', {{x1:e[0],y1:e[1],x2:e[2],y2:e[3],
      stroke:COLORS[player],'stroke-width':7,'stroke-linecap':'round'}}));
  }}

  // Buildings
  const bl = document.getElementById('buildings-layer');
  bl.innerHTML = '';
  for (const [vid, b] of Object.entries(f.buildings)) {{
    const v = VERTS[vid]; if (!v) continue;
    const fn = b.building === 'city' ? makeCity : makeSettlement;
    bl.appendChild(fn(v[0], v[1], COLORS[b.player]));
  }}

  // Robber
  const tc = TILE_CENTERS[f.robber.join(',')];
  if (tc) {{
    document.getElementById('robber').setAttribute('cx', tc[0]);
    document.getElementById('robber').setAttribute('cy', tc[1]);
    document.getElementById('robber-t').setAttribute('x', tc[0]);
    document.getElementById('robber-t').setAttribute('y', tc[1]+5);
  }}

  // Player panels
  f.players.forEach(p => {{
    const panel = document.getElementById('player-' + p.pid);
    if (!panel) return;
    panel.classList.toggle('active', p.pid === f.active_player);
    panel.querySelector('.p-vp').textContent = p.vp + ' VP';
    panel.querySelector('.p-hand').innerHTML =
      Object.entries(p.hand).filter(([,v]) => v > 0)
        .map(([k,v]) => `<span class="chip" style="background:${{RES_COLORS[k]}}">${{k[0]}}${{v}}</span>`)
        .join('') || '<span style="color:#555;font-size:11px">empty</span>';
    panel.querySelector('.p-builds').textContent =
      `⬡${{p.num_settlements}} ◉${{p.num_cities}} ─${{p.num_roads}} 🃏${{p.dev_cards_count}}`;
  }});

  // Status bar
  document.getElementById('phase-badge').textContent =
    f.phase + (f.turn ? `  T${{f.turn}}` : '');
  document.getElementById('frame-info').textContent = `${{++frameCount}} frames`;
  document.getElementById('event-box').textContent = f.description;
  const logEl = document.getElementById('log-box');
  logEl.textContent = f.log;
  logEl.scrollTop = logEl.scrollHeight;
}}

// ── SSE connection ────────────────────────────────────────────────────────────

const evtSource = new EventSource('/events');

evtSource.onopen = () => {{
  document.getElementById('conn-dot').className = 'conn-dot dot-live';
  document.getElementById('event-box').textContent = 'Connected — waiting for first move…';
}};

evtSource.onmessage = e => {{
  lastEventMs = Date.now();
  renderFrame(JSON.parse(e.data));
}};

evtSource.addEventListener('gameover', () => {{
  evtSource.close();
  document.getElementById('conn-dot').className = 'conn-dot dot-done';
  document.getElementById('pause-btn').disabled = true;
  document.getElementById('pause-btn').textContent = 'Game over';
  document.getElementById('thinking').style.display = 'none';
}});

evtSource.onerror = () => {{
  document.getElementById('conn-dot').className = 'conn-dot dot-error';
}};

// Thinking indicator (LLM agents have gaps between decisions)
setInterval(() => {{
  const gap = Date.now() - lastEventMs;
  const show = gap > 2000 && evtSource.readyState === 1 && frameCount > 0;
  document.getElementById('thinking').style.display = show ? 'flex' : 'none';
}}, 500);

// Pause / resume
document.getElementById('pause-btn').onclick = async () => {{
  const res = await fetch('/pause', {{method: 'POST'}});
  const {{paused: isPaused}} = await res.json();
  document.getElementById('pause-btn').textContent = isPaused ? '▶ Resume' : '⏸ Pause';
}};
</script>
</body>
</html>"""


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Catan live simulation server")
    parser.add_argument("seed", type=int, nargs="?", default=42)
    parser.add_argument("model", nargs="?", default=None,
                        help="Ollama model name (omit for random agents)")
    parser.add_argument("--delay", type=float, default=None,
                        help="Seconds between frames (default: 0.5 for random, 0 for LLM)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rl", metavar="CHECKPOINT", default=None,
                        help="Path to RL policy .pt checkpoint")
    parser.add_argument("--rl-seats", type=int, nargs="+", default=[0],
                        help="Seat indices (0-3) to assign to the RL agent (default: 0)")
    args = parser.parse_args()

    seed: int = args.seed
    model: Optional[str] = args.model
    port: int = args.port
    rl_checkpoint: Optional[str] = args.rl
    rl_seats: list = args.rl_seats if rl_checkpoint else []
    delay: float = args.delay if args.delay is not None else (0.0 if (model or rl_checkpoint) else 0.5)

    game = CatanGame(seed=seed)

    # Build per-seat agents
    from random_agent import RandomAgent
    agents = [RandomAgent(pid=i, seed=seed * 17 + i * 31) for i in range(4)]

    if rl_checkpoint:
        from policy import CatanPolicy, FEATURE_DIM
        from rl_agent import RLAgent
        policy = CatanPolicy.load(rl_checkpoint, input_dim=FEATURE_DIM, hidden=128)
        for seat in rl_seats:
            agents[seat] = RLAgent(pid=seat, policy=policy, training=False)
        print(f"  RL seats: {rl_seats}  checkpoint: {rl_checkpoint}")

    if model:
        from llm_agent import OllamaAgent
        for i in range(4):
            if i not in rl_seats:
                agents[i] = OllamaAgent(pid=i, model=model)
        print(f"  LLM seats: {[i for i in range(4) if i not in rl_seats]}  model: {model}")

    seat_desc = []
    for i in range(4):
        if i in rl_seats:
            seat_desc.append(f"P{i}:RL")
        elif model:
            seat_desc.append(f"P{i}:LLM")
        else:
            seat_desc.append(f"P{i}:heuristic")
    print(f"  Lineup: {', '.join(seat_desc)}  |  delay: {delay}s/frame")

    state = GameState()
    stop_event = threading.Event()

    sim = threading.Thread(
        target=run_simulation,
        args=(game, agents, state, delay, stop_event),
        daemon=True,
    )

    html = build_live_html(game.board, seed, model)
    CatanLiveHandler.state = state
    CatanLiveHandler.html_bytes = html.encode()

    sim.start()

    ThreadingHTTPServer.allow_reuse_address = True
    try:
        server = ThreadingHTTPServer(("localhost", port), CatanLiveHandler)
    except OSError:
        server = ThreadingHTTPServer(("localhost", 0), CatanLiveHandler)
        port = server.server_address[1]
        print(f"  Port {args.port} in use — using {port} instead")
    url = f"http://localhost:{port}"  # port may have changed to fallback
    webbrowser.open(url)
    print(f"Live simulation → {url}  (Ctrl+C to stop)")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping…")
        stop_event.set()
        state.finish()
        server.shutdown()


if __name__ == "__main__":
    main()
