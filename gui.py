"""Renders the Catan board as SVG/HTML in a browser. No dependencies beyond stdlib."""

import json
import math
import os
import tempfile
import webbrowser
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from board import Board, Resource, PortType

if TYPE_CHECKING:
    from simulate import Frame

# ── Colors ───────────────────────────────────────────────────────────────────

RESOURCE_FILL: Dict[Resource, str] = {
    Resource.WOOD:   "#2D6A2D",
    Resource.BRICK:  "#B84C2C",
    Resource.SHEEP:  "#78C850",
    Resource.WHEAT:  "#F0C040",
    Resource.ORE:    "#8090A0",
    Resource.DESERT: "#E8D4A0",
}

RESOURCE_LABEL: Dict[Resource, str] = {
    Resource.WOOD:   "Wood",
    Resource.BRICK:  "Brick",
    Resource.SHEEP:  "Sheep",
    Resource.WHEAT:  "Wheat",
    Resource.ORE:    "Ore",
    Resource.DESERT: "Desert",
}

PORT_COLOR: Dict[PortType, str] = {
    PortType.GENERIC: "#D4A847",
    PortType.WOOD:    "#2D6A2D",
    PortType.BRICK:   "#B84C2C",
    PortType.SHEEP:   "#78C850",
    PortType.WHEAT:   "#F0C040",
    PortType.ORE:     "#8090A0",
}

NUMBER_DOTS: Dict[int, int] = {
    2: 1, 3: 2, 4: 3, 5: 4, 6: 5,
    8: 5, 9: 4, 10: 3, 11: 2, 12: 1,
}

PLAYER_COLORS = ["#E74C3C", "#3498DB", "#E67E22", "#BDC3C7"]
PLAYER_NAMES  = ["Red", "Blue", "Orange", "White"]

OCEAN   = "#1A6BA0"
HEX_PX  = 72
SVG_W   = 900
SVG_H   = 860
OX      = SVG_W / 2
OY      = SVG_H / 2 - 10


# ── Coordinate helpers ────────────────────────────────────────────────────────

def px(x: float, y: float) -> Tuple[float, float]:
    return (x * HEX_PX + OX, y * HEX_PX + OY)


def pts_str(points: List[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


# ── SVG element builders ──────────────────────────────────────────────────────

def svg_polygon(points: List[Tuple[float, float]], fill: str, stroke: str = "#222", sw: float = 2) -> str:
    return f'<polygon points="{pts_str(points)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def svg_circle(cx: float, cy: float, r: float, fill: str, stroke: str = "#333", sw: float = 1, **attrs) -> str:
    extra = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


def svg_line(x1: float, y1: float, x2: float, y2: float, stroke: str, sw: float = 3, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}/>'


def svg_text(x: float, y: float, text: str, size: int, fill: str, bold: bool = False, anchor: str = "middle") -> str:
    weight = "bold" if bold else "normal"
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}">{text}</text>'


# ── Board renderer ────────────────────────────────────────────────────────────

def render_board(board: Board) -> str:
    parts: List[str] = []

    # Ocean background
    parts.append(f'<rect width="{SVG_W}" height="{SVG_H}" fill="{OCEAN}"/>')

    # Tiles
    for pos, tile in board.tiles.items():
        corners = [px(x, y) for x, y in board._tile_corners(*pos)]
        parts.append(svg_polygon(corners, RESOURCE_FILL[tile.resource]))

    # Ports (thick colored edges)
    for port in board.ports:
        c1 = board._vid_to_coord[port.v1]
        c2 = board._vid_to_coord[port.v2]
        x1, y1 = px(*c1)
        x2, y2 = px(*c2)
        parts.append(svg_line(x1, y1, x2, y2, PORT_COLOR[port.port_type], sw=8))

    # Border edges (dashed, light blue)
    for e in board.edges.values():
        if not e.is_border:
            continue
        c1 = board._vid_to_coord[e.v1]
        c2 = board._vid_to_coord[e.v2]
        x1, y1 = px(*c1)
        x2, y2 = px(*c2)
        parts.append(svg_line(x1, y1, x2, y2, "#7BBFDC", sw=1.5, dash="5,3"))

    # Number tokens
    for pos, tile in board.tiles.items():
        if tile.number is None:
            continue
        tcx, tcy = px(*board._tile_center(*pos))
        r = 22
        parts.append(svg_circle(tcx, tcy, r, "white", "#999", sw=1))
        ink = "#CC0000" if tile.number in (6, 8) else "#111"
        parts.append(svg_text(tcx, tcy - 3, str(tile.number), 16, ink, bold=True))
        # Probability dots
        dots = NUMBER_DOTS.get(tile.number, 0)
        gap, dr = 5, 2
        sx = tcx - (dots - 1) * gap / 2
        for d in range(dots):
            parts.append(svg_circle(sx + d * gap, tcy + 11, dr, ink, ink, sw=0))

    # Robber
    for pos, tile in board.tiles.items():
        if tile.has_robber:
            tcx, tcy = px(*board._tile_center(*pos))
            parts.append(svg_circle(tcx, tcy, 14, "#111", "white", sw=2))
            parts.append(svg_text(tcx, tcy + 5, "R", 12, "white", bold=True))

    # Resource labels on tiles
    for pos, tile in board.tiles.items():
        tcx, tcy = px(*board._tile_center(*pos))
        label = RESOURCE_LABEL[tile.resource]
        parts.append(svg_text(tcx, tcy - 28, label, 9, "white" if tile.resource != Resource.DESERT else "#555"))

    # Port labels (nudged outward)
    for port in board.ports:
        c1 = board._vid_to_coord[port.v1]
        c2 = board._vid_to_coord[port.v2]
        mx = (c1[0] + c2[0]) / 2
        my = (c1[1] + c2[1]) / 2
        px2, py2 = px(mx, my)
        # Nudge outward
        dx, dy = px2 - OX, py2 - OY
        norm = math.hypot(dx, dy) or 1
        lx = px2 + dx / norm * 18
        ly = py2 + dy / norm * 18
        parts.append(svg_text(lx, ly + 4, port.port_type.value, 9, "white", bold=True))

    # Vertices — interactive: highlight on hover, show tooltip
    vertex_elements: List[str] = []
    for vid, coord in board._vid_to_coord.items():
        vx, vy = px(*coord)
        v = board.vertices[vid]
        tiles_str = "|".join(f"{q},{r}" for q, r in v.adjacent_tiles)
        edges_str = "|".join(str(e) for e in v.adjacent_edges)
        vertex_elements.append(
            f'<circle cx="{vx:.2f}" cy="{vy:.2f}" r="5" fill="white" stroke="#333" stroke-width="1"'
            f' class="vertex" data-vid="{vid}" data-tiles="{tiles_str}" data-edges="{edges_str}"'
            f' onmouseenter="showTip(evt,{vid},\'{tiles_str}\',\'{edges_str}\')"'
            f' onmouseleave="hideTip()"/>'
        )
    parts.extend(vertex_elements)

    return "\n".join(parts)


# ── Legend ────────────────────────────────────────────────────────────────────

def render_legend(board: Board) -> str:
    items = [
        (RESOURCE_FILL[r], RESOURCE_LABEL[r])
        for r in Resource
    ]
    parts: List[str] = []
    x, y = 20, 20
    parts.append(f'<rect x="10" y="10" width="115" height="{len(items)*22+14}" rx="6" fill="rgba(0,0,0,0.5)"/>')
    for fill, label in items:
        parts.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{fill}" rx="2"/>')
        parts.append(svg_text(x + 20, y + 11, label, 11, "white", anchor="start"))
        y += 22
    return "\n".join(parts)


# ── Stats bar ─────────────────────────────────────────────────────────────────

def render_stats(board: Board) -> str:
    n_border = sum(1 for e in board.edges.values() if e.is_border)
    text = (
        f"Tiles: {len(board.tiles)}  |  "
        f"Vertices: {len(board.vertices)}  |  "
        f"Edges: {len(board.edges)}  |  "
        f"Border edges: {n_border}  |  "
        f"Ports: {len(board.ports)}"
    )
    parts = [
        f'<rect x="0" y="{SVG_H-28}" width="{SVG_W}" height="28" fill="rgba(0,0,0,0.6)"/>',
        svg_text(SVG_W / 2, SVG_H - 10, text, 12, "#ddd"),
    ]
    return "\n".join(parts)


# ── Full HTML page ────────────────────────────────────────────────────────────

def build_html(board: Board) -> str:
    board_svg  = render_board(board)
    legend_svg = render_legend(board)
    stats_svg  = render_stats(board)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Catan Board</title>
<style>
  body {{ margin:0; background:#111; display:flex; flex-direction:column; align-items:center; font-family:Arial,sans-serif; }}
  h1   {{ color:#eee; margin:12px 0 4px; font-size:18px; }}
  svg  {{ display:block; }}
  #tip {{ position:fixed; background:rgba(0,0,0,0.8); color:#eee; padding:6px 10px;
           border-radius:6px; font-size:12px; pointer-events:none; display:none; white-space:pre; }}
  .vertex {{ cursor:crosshair; }}
  .vertex:hover {{ fill:#FFD700; }}
</style>
</head>
<body>
<h1>Catan Board — verification view</h1>
<div id="tip"></div>
<svg width="{SVG_W}" height="{SVG_H}" xmlns="http://www.w3.org/2000/svg">
{board_svg}
{legend_svg}
{stats_svg}
</svg>
<script>
const tip = document.getElementById('tip');
function showTip(evt, vid, tiles, edges) {{
  const tileList = tiles ? tiles.split('|').map(t => '(' + t + ')').join(' ') : '—';
  const edgeList = edges ? edges.split('|').join(', ') : '—';
  tip.textContent = `Vertex ${{vid}}\\nTiles: ${{tileList}}\\nEdges: ${{edgeList}}`;
  tip.style.display = 'block';
  tip.style.left = (evt.clientX + 14) + 'px';
  tip.style.top  = (evt.clientY - 10) + 'px';
}}
function hideTip() {{ tip.style.display = 'none'; }}
document.addEventListener('mousemove', e => {{
  tip.style.left = (e.clientX + 14) + 'px';
  tip.style.top  = (e.clientY - 10) + 'px';
}});
</script>
</body>
</html>"""


# ── Entry point ───────────────────────────────────────────────────────────────

def show(board: Board) -> None:
    html = build_html(board)
    fd, path = tempfile.mkstemp(suffix=".html", prefix="catan_board_")
    with os.fdopen(fd, "w") as f:
        f.write(html)
    webbrowser.open(f"file://{path}")
    print(f"Board rendered → {path}")


# ── Replay rendering ──────────────────────────────────────────────────────────

def _board_js_data(board: Board) -> str:
    """Emit JS constants for vertex/edge pixel positions and tile centres."""
    verts = {
        str(vid): [round(x * HEX_PX + OX, 2), round(y * HEX_PX + OY, 2)]
        for vid, (x, y) in board._vid_to_coord.items()
    }
    edges = {
        str(eid): [
            round(board._vid_to_coord[e.v1][0] * HEX_PX + OX, 2),
            round(board._vid_to_coord[e.v1][1] * HEX_PX + OY, 2),
            round(board._vid_to_coord[e.v2][0] * HEX_PX + OX, 2),
            round(board._vid_to_coord[e.v2][1] * HEX_PX + OY, 2),
        ]
        for eid, e in board.edges.items()
    }
    centers = {
        f"{q},{r}": [
            round(cx * HEX_PX + OX, 2),
            round(cy * HEX_PX + OY, 2),
        ]
        for (q, r) in board.tiles
        for cx, cy in [board._tile_center(q, r)]
    }
    return (
        f"const VERTS={json.dumps(verts, separators=(',',':'))};\n"
        f"const EDGES={json.dumps(edges, separators=(',',':'))};\n"
        f"const TILE_CENTERS={json.dumps(centers, separators=(',',':'))};\n"
    )


def render_board_replay(board: Board) -> str:
    """Static SVG layers for the replay view (no vertex dots; robber is a named element)."""
    parts: List[str] = []

    parts.append(f'<rect width="{SVG_W}" height="{SVG_H}" fill="{OCEAN}"/>')

    for pos, tile in board.tiles.items():
        corners = [px(x, y) for x, y in board._tile_corners(*pos)]
        parts.append(svg_polygon(corners, RESOURCE_FILL[tile.resource]))

    for port in board.ports:
        x1, y1 = px(*board._vid_to_coord[port.v1])
        x2, y2 = px(*board._vid_to_coord[port.v2])
        parts.append(svg_line(x1, y1, x2, y2, PORT_COLOR[port.port_type], sw=8))

    for e in board.edges.values():
        if not e.is_border:
            continue
        x1, y1 = px(*board._vid_to_coord[e.v1])
        x2, y2 = px(*board._vid_to_coord[e.v2])
        parts.append(svg_line(x1, y1, x2, y2, "#7BBFDC", sw=1.5, dash="5,3"))

    # Dynamic layers — filled by JavaScript
    parts.append('<g id="roads-layer"></g>')
    parts.append('<g id="buildings-layer"></g>')

    # Number tokens (on top of roads/buildings)
    for pos, tile in board.tiles.items():
        if tile.number is None:
            continue
        tcx, tcy = px(*board._tile_center(*pos))
        r = 22
        parts.append(svg_circle(tcx, tcy, r, "white", "#999", sw=1))
        ink = "#CC0000" if tile.number in (6, 8) else "#111"
        parts.append(svg_text(tcx, tcy - 3, str(tile.number), 16, ink, bold=True))
        dots = NUMBER_DOTS.get(tile.number, 0)
        gap, dr = 5, 2
        sx = tcx - (dots - 1) * gap / 2
        for d in range(dots):
            parts.append(svg_circle(sx + d * gap, tcy + 11, dr, ink, ink, sw=0))

    # Resource labels
    for pos, tile in board.tiles.items():
        tcx, tcy = px(*board._tile_center(*pos))
        label = RESOURCE_LABEL[tile.resource]
        parts.append(svg_text(tcx, tcy - 28, label, 9,
                               "white" if tile.resource != Resource.DESERT else "#555"))

    # Port labels
    for port in board.ports:
        c1, c2 = board._vid_to_coord[port.v1], board._vid_to_coord[port.v2]
        mx, my = (c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2
        px2, py2 = px(mx, my)
        dx, dy = px2 - OX, py2 - OY
        norm = math.hypot(dx, dy) or 1
        lx, ly = px2 + dx / norm * 18, py2 + dy / norm * 18
        parts.append(svg_text(lx, ly + 4, port.port_type.value, 9, "white", bold=True))

    # Robber (named — JS moves it each frame)
    parts.append('<circle id="robber" r="14" fill="#111" stroke="white" stroke-width="2"/>')
    parts.append('<text id="robber-t" text-anchor="middle" font-size="12" font-weight="bold" fill="white">R</text>')

    # Subtle vertex reference dots
    for vid, (vx_l, vy_l) in board._vid_to_coord.items():
        vx, vy = px(vx_l, vy_l)
        parts.append(f'<circle cx="{vx:.2f}" cy="{vy:.2f}" r="3" fill="rgba(255,255,255,0.25)" stroke="none"/>')

    return "\n".join(parts)


def build_replay_html(board: Board, frames: "List[Frame]") -> str:
    board_data_js = _board_js_data(board)
    frames_js = json.dumps(
        [
            {
                "description": f.description,
                "buildings": f.buildings,
                "roads": f.roads,
                "robber": f.robber,
                "players": f.players,
                "active_player": f.active_player,
                "phase": f.phase,
                "turn": f.turn,
                "log": f.log,
            }
            for f in frames
        ],
        separators=(",", ":"),
    )
    board_svg = render_board_replay(board)
    n_frames = len(frames)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Catan Simulation Replay</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#0d0d0d;color:#eee;font-family:Arial,sans-serif;overflow-x:hidden}}
#wrap{{display:flex;align-items:flex-start;gap:12px;padding:10px;max-width:1160px;margin:0 auto}}
#board-col{{flex:0 0 {SVG_W}px}}
h1{{font-size:15px;color:#aaa;margin-bottom:6px;text-align:center}}
#sidebar{{flex:1;display:flex;flex-direction:column;gap:8px;min-width:200px}}
.panel{{border-radius:8px;padding:10px;border:2px solid transparent;transition:border-color .2s}}
.panel.active{{border-color:#FFD700!important}}
.p-header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.p-name{{font-weight:bold;font-size:14px}}
.p-vp{{font-size:20px;font-weight:bold}}
.p-hand{{display:flex;flex-wrap:wrap;gap:4px;margin:4px 0}}
.chip{{padding:2px 6px;border-radius:10px;font-size:11px;font-weight:bold;color:#111}}
.p-builds{{font-size:11px;color:#bbb;margin-top:4px}}
#event-box{{background:#1a1a1a;border-radius:6px;padding:8px;font-size:13px;line-height:1.4;min-height:40px;color:#FFD700}}
#log-box{{background:#111;border-radius:6px;padding:8px;font-size:11px;font-family:monospace;color:#888;white-space:pre-line;max-height:220px;overflow-y:auto}}
#controls{{display:flex;align-items:center;gap:8px;padding:8px 4px;background:#111;border-radius:6px;margin-top:6px;flex-wrap:wrap}}
#controls button{{background:#333;color:#eee;border:none;border-radius:4px;padding:5px 12px;cursor:pointer;font-size:13px}}
#controls button:hover{{background:#555}}
#seek{{flex:1;min-width:120px}}
#frame-counter{{font-size:12px;color:#aaa;white-space:nowrap}}
#phase-badge{{font-size:11px;padding:3px 8px;background:#333;border-radius:10px;color:#aaa}}
</style>
</head>
<body>
<div id="wrap">
  <div id="board-col">
    <h1>Catan Simulation Replay</h1>
    <svg width="{SVG_W}" height="{SVG_H}" xmlns="http://www.w3.org/2000/svg">
{board_svg}
    </svg>
    <div id="controls">
      <button onclick="go(0)">⏮</button>
      <button onclick="prev()">◀</button>
      <button id="play-btn" onclick="togglePlay()">⏵ Play</button>
      <button onclick="next()">▶</button>
      <button onclick="go(FRAMES.length-1)">⏭</button>
      <input type="range" id="seek" min="0" max="{n_frames - 1}" value="0" step="1">
      <span id="frame-counter">1 / {n_frames}</span>
      <span id="phase-badge">—</span>
    </div>
  </div>
  <div id="sidebar">
    {"".join(
        f'<div id="player-{i}" class="panel" style="background:rgba({r},{g},{b},0.15);border-color:rgba({r},{g},{b},0.3)">'
        f'<div class="p-header"><span class="p-name" style="color:{PLAYER_COLORS[i]}">P{i} · {PLAYER_NAMES[i]}</span>'
        f'<span class="p-vp" style="color:{PLAYER_COLORS[i]}">0 VP</span></div>'
        f'<div class="p-hand"></div>'
        f'<div class="p-builds">⬡0 ◉0 ─0 🃏0</div>'
        f'</div>'
        for i, (r, g, b) in enumerate([
            (231, 76, 60), (52, 152, 219), (230, 126, 34), (189, 195, 199)
        ])
    )}
    <div id="event-box">—</div>
    <div id="log-box"></div>
  </div>
</div>
<script>
{board_data_js}
const FRAMES = {frames_js};
const COLORS = {json.dumps(PLAYER_COLORS)};
const RES_COLORS = {{WOOD:'#2D6A2D',BRICK:'#B84C2C',SHEEP:'#78C850',WHEAT:'#F0C040',ORE:'#8090A0'}};
const NS = 'http://www.w3.org/2000/svg';
let frame = 0, playing = false, timer = null;

function mksvg(tag, attrs) {{
  const el = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}}

function makeSettlement(cx, cy, color) {{
  const g = document.createElementNS(NS, 'g');
  // Walls + roof as a single house-silhouette polygon (1.5× scale)
  g.appendChild(mksvg('polygon', {{
    points: `${{cx-9}},${{cy+8}} ${{cx+9}},${{cy+8}} ${{cx+9}},${{cy-3}} ${{cx+12}},${{cy-3}} ${{cx}},${{cy-17}} ${{cx-12}},${{cy-3}} ${{cx-9}},${{cy-3}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  // Door
  g.appendChild(mksvg('rect', {{x: cx-3, y: cy+2, width: 6, height: 6,
    fill: 'rgba(0,0,0,0.4)', 'stroke-width': 0}}));
  return g;
}}

function makeCity(cx, cy, color) {{
  const g = document.createElementNS(NS, 'g');
  // Left (shorter) building — 1.5× scale
  g.appendChild(mksvg('rect', {{x: cx-15, y: cy, width: 12, height: 8,
    fill: color, stroke: '#111', 'stroke-width': 1.5}}));
  g.appendChild(mksvg('polygon', {{
    points: `${{cx-18}},${{cy}} ${{cx-2}},${{cy}} ${{cx-9}},${{cy-11}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  // Right (taller) building — 1.5× scale
  g.appendChild(mksvg('rect', {{x: cx-3, y: cy-5, width: 15, height: 13,
    fill: color, stroke: '#111', 'stroke-width': 1.5}}));
  // Right roof: peak at (cx+5, cy-18), right eave at (cx+14, cy-5)
  g.appendChild(mksvg('polygon', {{
    points: `${{cx-6}},${{cy-5}} ${{cx+14}},${{cy-5}} ${{cx+5}},${{cy-18}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  // Chimney — parallelogram: base follows right roof slope (Δy/Δx = 13/9)
  // x=cx+6→cx+10; bottom-left cy-17, bottom-right cy-11; 8-unit vertical walls
  g.appendChild(mksvg('polygon', {{
    points: `${{cx+6}},${{cy-25}} ${{cx+10}},${{cy-19}} ${{cx+10}},${{cy-11}} ${{cx+6}},${{cy-17}}`,
    fill: color, stroke: '#111', 'stroke-width': 1.5
  }}));
  // Doors
  g.appendChild(mksvg('rect', {{x: cx-12, y: cy+2, width: 5, height: 6,
    fill: 'rgba(0,0,0,0.4)', 'stroke-width': 0}}));
  g.appendChild(mksvg('rect', {{x: cx+2, y: cy+2, width: 6, height: 6,
    fill: 'rgba(0,0,0,0.4)', 'stroke-width': 0}}));
  return g;
}}

function renderFrame(i) {{
  const f = FRAMES[i];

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
    const isActive = p.pid === f.active_player;
    panel.classList.toggle('active', isActive);
    panel.querySelector('.p-vp').textContent = p.vp + ' VP';
    const handEl = panel.querySelector('.p-hand');
    handEl.innerHTML = Object.entries(p.hand)
      .filter(([,v]) => v > 0)
      .map(([k,v]) => `<span class="chip" style="background:${{RES_COLORS[k]}}">${{k[0]}}${{v}}</span>`)
      .join('') || '<span style="color:#555;font-size:11px">empty</span>';
    panel.querySelector('.p-builds').textContent =
      `⬡${{p.num_settlements}} ◉${{p.num_cities}} ─${{p.num_roads}} 🃏${{p.dev_cards_count}}`;
  }});

  // Controls
  document.getElementById('frame-counter').textContent = `${{i+1}} / ${{FRAMES.length}}`;
  document.getElementById('phase-badge').textContent = f.phase + (f.turn ? `  T${{f.turn}}` : '');
  document.getElementById('seek').value = i;
  document.getElementById('event-box').textContent = f.description;
  const logEl = document.getElementById('log-box');
  logEl.textContent = f.log;
  logEl.scrollTop = logEl.scrollHeight;
}}

function go(i)  {{ frame = Math.max(0, Math.min(FRAMES.length-1, i)); renderFrame(frame); }}
function prev() {{ go(frame-1); }}
function next() {{ go(frame+1); }}
function togglePlay() {{
  playing = !playing;
  document.getElementById('play-btn').textContent = playing ? '⏸ Pause' : '⏵ Play';
  if (playing) {{
    timer = setInterval(() => {{
      if (frame >= FRAMES.length-1) {{ playing=false; clearInterval(timer);
        document.getElementById('play-btn').textContent='⏵ Play'; }}
      else {{ frame++; renderFrame(frame); }}
    }}, 700);
  }} else {{ clearInterval(timer); }}
}}

document.getElementById('seek').addEventListener('input', e => go(parseInt(e.target.value)));
document.addEventListener('keydown', e => {{
  if (e.key==='ArrowRight'||e.key==='ArrowDown') {{ e.preventDefault(); next(); }}
  else if (e.key==='ArrowLeft'||e.key==='ArrowUp') {{ e.preventDefault(); prev(); }}
  else if (e.key===' ') {{ e.preventDefault(); togglePlay(); }}
}});

renderFrame(0);
</script>
</body>
</html>"""


def show_replay(board: Board, frames: "List[Frame]") -> None:
    html = build_replay_html(board, frames)
    fd, path = tempfile.mkstemp(suffix=".html", prefix="catan_replay_")
    with os.fdopen(fd, "w") as f:
        f.write(html)
    webbrowser.open(f"file://{path}")
    print(f"Replay opened → {path}")


if __name__ == "__main__":
    board = Board(seed=42)
    show(board)
