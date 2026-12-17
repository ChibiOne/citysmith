"""A town on sloping ground: real heights in, terraces out.

The rest of the build stands everything on one flat ``grade``. This module
turns a height field (feet per tile, from Azgaar via DungeonSlabForge's
``tools/forge/city-ground.mjs``) into a whole number of *courses* per cell, and
the build then does three things with it:

1. **The landscape passes get it as a drop.** They already read a per-cell
   drop below grade (`build.edge_taper`), so a cell that stands ``n`` courses
   up is simply a drop of ``-n * course`` merged into that dict
   (:meth:`Relief.drops`), and every terrain, yard, fence and dressing pass
   follows the ground without knowing why.
2. **The structure is lifted after it is built** (:func:`lift_structure`).
   A building stands on ONE level -- its terrace -- so its shell, floors and
   roof go up together; anything else (the town wall, its towers and stairs)
   goes up by the level of the cell it stands in.
3. **Every face a step exposes is filled** (:func:`skirt`): solid blocks under
   the higher cell down to its lowest neighbour, earth under open ground and
   stone under buildings, streets and the wall -- a foundation on the downhill
   side of a house, a retaining wall where a plot is cut into the hill.

How the levels are chosen (:func:`plan`), in this order because each step
leans on the one before:

* **Ways first.** Streets, lanes, plazas, courts and the wall's own cells are
  smoothed so neighbours never differ by more than `STREET_STEP` courses (the
  largest 1-Lipschitz function under the ground and the smallest over it,
  averaged). A plaza is one node -- its cells cost nothing to cross -- so it
  comes out level.
* **Then buildings**, one level each: the level of the street outside its door
  where it has one (a house on a hill keeps its door at the street and its
  cellar on the downhill side), clamped to the ground under its footprint;
  otherwise the footprint's median.
* **Then plots**: open ground within `PLOT_REACH` of a building is levelled to
  it, so the yard is a terrace and the hill is cut back at its edge rather
  than against the wall.
* **Then the rest**, one level per 2x2 block on the terrain pass's own even
  grid, so open country still sheets in 2x2 tiles.

A TaleSpire paste rounds every tile to a quarter tile vertically (found in the
DungeonSlabForge paste work), which is why the course is 0.25.
"""

from __future__ import annotations

import heapq
import json
import math
import statistics
from dataclasses import dataclass, field

#: One course, in tiles. A paste snaps tiles to a quarter tile vertically, so
#: anything finer would be rounded away in game.
COURSE = 0.25

#: How many courses one street cell may stand above the next. A cobble tile is
#: a quarter tile thick, so one course is a kerb you step up, not a wall.
STREET_STEP = 1

#: How far a building's terrace reaches into the open ground round it, in
#: cells. Two cells is a yard; the hill is cut back beyond it.
PLOT_REACH = 2

#: Feet in one tile.
TILE_FEET = 5.0

#: How many courses the way beside a building may stand above its floor: one
#: course is a kerb against the wall; a tile buried half a storey.
BURY_SLOP = 1

#: How far a shell's foot may sit off its floor and still be on it. The build
#: sinks a panel taller than its storey by the excess (`Tavern Wall 01` is
#: 2.03 against 2.00), so 3,106 wall cells of one hillside city stand 0.03 into the floor
#: by design; a real terrace error is a quarter tile at least.
SHELL_SLOP = 0.05


@dataclass
class Relief:
    """Ground levels for a town, in whole courses above its lowest point."""

    width: int
    depth: int
    level: dict[tuple[int, int], int]
    building: dict[str, int]
    course: float = COURSE
    #: The raw ground, in courses (float), for reporting how far the terraces
    #: stray from it.
    raw: dict[tuple[int, int], float] = field(default_factory=dict)
    #: When the town is a slice laid into a bigger board (DungeonSlabForge's
    #: Azgaar battle maps), the board's ground top, in tiles, at each cell just
    #: outside the map. Then the map has no ragged fringe and no fall at its
    #: edge -- the board's ground carries on there -- and the fill under an edge
    #: cell goes down to the board's ground rather than to the town's lowest.
    edge: dict[tuple[int, int], float] | None = None

    def lift(self, cell: tuple[int, int]) -> float:
        """How far, in tiles, the ground at ``cell`` stands above grade."""
        return self.level.get(cell, 0) * self.course

    def drops(self, taper: dict[tuple[int, int], float | None]
              ) -> dict[tuple[int, int], float | None]:
        """The edge taper with the relief merged in, as drops below grade.

        A bitten fringe cell stays ``None``; everything else is the taper's
        drop (or zero) minus this cell's rise.
        """
        out: dict[tuple[int, int], float | None] = {}
        for z in range(self.depth):
            for x in range(self.width):
                c = (x, z)
                t = taper.get(c, 0.0)
                out[c] = None if t is None else t - self.lift(c)
        return out

    def summary(self) -> str:
        lv = list(self.level.values())
        off = [abs(self.level[c] - r) for c, r in self.raw.items()]
        return (f"relief: {min(lv)}..{max(lv)} courses "
                f"({(max(lv) - min(lv)) * self.course:.2f} tiles), "
                f"{len(self.building)} building terraces, "
                f"terraced ground strays {max(off, default=0):.1f} courses "
                f"from the real ground at most, {statistics.fmean(off) if off else 0:.2f} on average")


def load_ground(path, tm) -> list[list[float]]:
    """Read a ``city-ground.mjs`` file as feet per cell on ``tm``'s grid.

    The file's grid is centred on the burg and so is the town, so the two are
    aligned by their centres; a cell past the file's edge takes the nearest
    sample.
    """
    with open(path, encoding="utf-8") as fh:
        g = json.load(fh)
    gw, gd, feet = g["width"], g["depth"], g["feet"]
    if len(feet) != gw * gd:
        raise ValueError(f"{path}: {len(feet)} samples for a {gw}x{gd} grid")
    ox, oz = (gw - tm.width) // 2, (gd - tm.depth) // 2
    rows = []
    for z in range(tm.depth):
        gz = min(gd - 1, max(0, z + oz))
        rows.append([feet[gz * gw + min(gw - 1, max(0, x + ox))]
                     for x in range(tm.width)])
    return rows


def _lipschitz(nodes: set, raw: dict, step: float, free: dict) -> dict:
    """Round the mean of the tightest step-Lipschitz envelopes under and over ``raw``.

    ``free`` maps a node to a component id; moving between two nodes of the
    same component costs nothing, which flattens it.
    """
    def envelope(sign: int) -> dict:
        dist = {n: sign * raw[n] for n in nodes}
        heap = [(d, n) for n, d in dist.items()]
        heapq.heapify(heap)
        while heap:
            d, n = heapq.heappop(heap)
            if d > dist[n]:
                continue
            x, z = n
            for m in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)):
                if m not in dist:
                    continue
                cost = 0.0 if (n in free and free.get(m) == free[n]) else step
                if d + cost < dist[m]:
                    dist[m] = d + cost
                    heapq.heappush(heap, (dist[m], m))
        return {n: sign * d for n, d in dist.items()}

    upper = envelope(1)      # largest step-Lipschitz function <= raw
    lower = envelope(-1)     # smallest one >= raw
    return {n: math.floor((upper[n] + lower[n]) / 2 + 0.5) for n in nodes}


def _around(c):
    x, z = c
    return ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1))


def _components(cells: set) -> dict:
    comp: dict = {}
    for start in sorted(cells):
        if start in comp:
            continue
        comp[start] = start
        stack = [start]
        while stack:
            x, z = stack.pop()
            for m in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)):
                if m in cells and m not in comp:
                    comp[m] = start
                    stack.append(m)
    return comp


def plan(tm, feet: list[list[float]], *, exaggerate: float = 1.0,
         course: float = COURSE, datum_ft: float | None = None) -> Relief:
    """Choose a level for every cell. See the module docstring for the order.

    Levels count from the town's lowest ground, unless ``datum_ft`` says which
    height is level 0 (ground top at grade): a slice of a town on a battle map
    has to stand at the board's own heights.
    """
    from . import raster as R
    from .build import footprints

    low = min(min(row) for row in feet) if datum_ft is None else datum_ft
    raw = {(x, z): (feet[z][x] - low) / TILE_FEET * exaggerate / course
           for z in range(tm.depth) for x in range(tm.width)}
    level: dict[tuple[int, int], int] = {}

    # -- ways: streets, plazas, courts and the town wall --------------------
    way_surfaces = {R.STREET, R.LANE, R.PLAZA, R.COURT, R.PIER}
    gates = set(getattr(tm, "gates", ()) or ())
    ways = {(x, z) for z in range(tm.depth) for x in range(tm.width)
            if (tm.surface[z][x] in way_surfaces or tm.wall[z][x]
                or (x, z) in gates) and not tm.building[z][x]}
    plazas = {c for c in ways if tm.surface[c[1]][c[0]] == R.PLAZA}
    level.update(_lipschitz(ways, raw, STREET_STEP, _components(plazas)))

    # -- water: a pond or a channel is flat, at its lowest ground -----------
    water = {(x, z) for z in range(tm.depth) for x in range(tm.width)
             if tm.surface[z][x] == R.WATER}
    comp = _components(water)
    lowest: dict = {}
    for c, k in comp.items():
        lowest[k] = min(lowest.get(k, math.inf), raw[c])
    for c, k in comp.items():
        level[c] = math.floor(lowest[k])

    # -- buildings: one terrace each ----------------------------------------
    plan_cells = footprints(tm)
    building: dict[str, int] = {}
    for bid, cells in sorted(plan_cells.items()):
        under = sorted(raw[c] for c in cells)
        lo, hi = math.floor(under[0]), math.ceil(under[-1])
        outside = []
        for x, z, side in tm.doors.get(bid, ()):
            dx, dz = {"n": (0, -1), "s": (0, 1), "e": (1, 0), "w": (-1, 0)}[side]
            if (x + dx, z + dz) in ways:
                outside.append(level[(x + dx, z + dz)])
        # A house with a front door on the street and a back door on a lane
        # stands between the two rather than on one and a storey off the other.
        at = (math.floor(statistics.median(outside) + 0.5) if outside
              else round(statistics.median(under)))
        at = min(hi, max(lo, at))
        # **Never sunk under the way beside it.** Clamped to its own ground
        # alone, a house beside a lane the smoothing had carried uphill stood a
        # tile below it -- half its ground floor under the cobbles, the
        # "half-houses" seen on the first hillside-city board (77 of 500 a tile deep).
        beside = [level[m] for c in cells for m in _around(c)
                  if m in ways and m not in cells]
        if beside:
            at = max(at, max(beside) - BURY_SLOP)
        building[bid] = at
        for c in cells:
            level[c] = building[bid]

    # -- plots: the open ground round a building is its yard, on its level --
    def plot_ground(c) -> bool:
        x, z = c
        return (0 <= x < tm.width and 0 <= z < tm.depth and c not in level
                and tm.surface[z][x] in (R.GROUND, R.MARSH, R.FIELD))

    frontier = [(c, bid) for bid, cells in sorted(plan_cells.items())
                for c in sorted(cells)]
    for _ in range(PLOT_REACH):
        nxt = []
        claimed: dict = {}
        for (x, z), bid in frontier:
            for m in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)):
                if plot_ground(m) and m not in claimed:
                    claimed[m] = bid
                    nxt.append((m, bid))
        for m, bid in claimed.items():
            level[m] = building[bid]
        frontier = nxt

    # -- open ground: one level per 2x2 block -------------------------------
    for bz in range(0, tm.depth, 2):
        for bx in range(0, tm.width, 2):
            quad = [(x, z) for z in (bz, bz + 1) for x in (bx, bx + 1)
                    if x < tm.width and z < tm.depth and (x, z) not in level]
            if not quad:
                continue
            v = round(statistics.fmean(raw[c] for c in quad))
            for c in quad:
                level[c] = v

    # -- and no yard or field buries a wall: ground against a building is cut
    # down to it (to the lower of two that share it; the higher one shows its
    # foundation on that side instead) --
    for c in list(level):
        x, z = c
        if c in ways or tm.building[z][x] or c in water:
            continue
        against = [building[tm.building[m[1]][m[0]]] for m in _around(c)
                   if tm.inside(*m) and tm.building[m[1]][m[0]] in building]
        if against:
            level[c] = min(level[c], min(against))

    base = min(level.values()) if datum_ft is None else 0
    if base:
        level = {c: v - base for c, v in level.items()}
        building = {b: v - base for b, v in building.items()}
    return Relief(tm.width, tm.depth, level, building, course,
                  raw={c: r - base for c, r in raw.items()})


def lift_structure(b, tm, relief: Relief, start: int, end: int | None = None) -> int:
    """Raise structure placements ``b.placements[start:end]`` onto their ground.

    A placement goes up with the building that laid it, so an eave over the
    street stays on its walls -- unless everything it occupies is another
    building's footprint: a roof running over the neighbour's cells was
    buried in the neighbour's volume on flat ground and has to stay there
    (A hillside city's barracks roof came out under the house next door's floor when it
    followed its own, lower, terrace). "Everything it occupies" and not its
    `cell_of`, because a wall on a shared boundary resolves to the cell across
    it. Anything laid by no building -- the wall's blocks, its towers, its
    stairs -- goes up by the level of the cell it stands in.
    """
    from .build import cell_of, placement_cells

    end = len(b.placements) if end is None else end
    moved = 0
    for i in range(start, end):
        p = b.placements[i]
        asset = b.byid.get(p.asset_id)
        group = b.group_of[i]
        if group in relief.building:
            owners = ({tm.building[z][x] if tm.inside(x, z) else ""
                       for x, z in placement_cells(asset, p)}
                      if asset is not None else set())
            other = owners.pop() if len(owners) == 1 else ""
            bid = other if other in relief.building else group
            dy = relief.building[bid] * relief.course
        else:
            cell = cell_of(p, asset) if asset is not None else (int(p.x), int(p.z))
            dy = relief.lift(cell)
        if dy:
            b.placements[i] = p.moved(dy=dy)
            moved += 1
    return moved


def skirt(b, tm, relief: Relief, drops: dict[tuple[int, int], float | None],
          grade: float) -> int:
    """Fill every face a step exposes; returns how many blocks it laid.

    For each laid cell, the ground mass has to reach down to the top of its
    lowest neighbour -- and at the edge of the map, or beside a cell the
    fringe left out, to the lowest ground anywhere, so the town stands on a
    solid base rather than a sheet hanging over the void. The blocks go under
    the cell's own surface tile, found in the placements so nothing overlaps
    it.
    """
    from . import raster as R
    from .build import LANDSCAPE, place_tile, placed_bounds

    earth = b.palette.resolve("terrace_earth") or b.palette.resolve("city_wall_core")
    stone = b.palette.resolve("terrace_stone") or earth
    if earth is None:
        return 0

    def top(c) -> float | None:
        x, z = c
        if not tm.inside(x, z) or tm.surface[z][x] == R.VOID:
            return None
        d = drops.get(c, 0.0)
        return None if d is None else grade - d

    floor_of: dict[tuple[int, int], float] = {}
    for p, layer in zip(b.placements, b.layer_of):
        if layer != LANDSCAPE or p.asset_id in b.prop_ids:
            continue
        a = b.byid.get(p.asset_id)
        if a is None or a.size_x < 0.9 or a.size_z < 0.9:
            continue
        x0, z0, x1, z1 = placed_bounds(a, p)
        for cx in range(math.floor(x0 + 1e-6), math.ceil(x1 - 1e-6)):
            for cz in range(math.floor(z0 + 1e-6), math.ceil(z1 - 1e-6)):
                t = top((cx, cz))
                if t is not None and abs(p.y + a.size_y - t) < 1e-6:
                    floor_of[(cx, cz)] = min(floor_of.get((cx, cz), math.inf), p.y)

    base = min(t for c in floor_of if (t := top(c)) is not None)
    edge = relief.edge or {}
    laid = 0
    for (x, z), bottom in sorted(floor_of.items()):
        if tm.surface[z][x] in (R.WATER, R.PIER):
            continue
        tops = [top(n) for n in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1))]
        need = min((edge.get(n, base) if t is None else t)
                   for n, t in zip(((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)), tops))
        if need >= bottom - 1e-6:
            continue
        hard = (tm.building[z][x] or tm.wall[z][x]
                or tm.surface[z][x] not in (R.GROUND, R.FIELD, R.MARSH))
        block = stone if hard else earth
        y = bottom
        while y > need + 1e-6:
            y -= block.size_y
            b.add(place_tile(block, x, z, y))
            laid += 1
    return laid


# -- the check -----------------------------------------------------------------

def _cells(a, p):
    from .build import placed_bounds
    x0, z0, x1, z1 = placed_bounds(a, p)
    return x1 - x0, z1 - z0, [
        (cx, cz) for cx in range(math.floor(x0 + 1e-6), math.ceil(x1 - 1e-6))
        for cz in range(math.floor(z0 + 1e-6), math.ceil(z1 - 1e-6))]


def ground_columns(placements, byid):
    """Per cell: the ground's top, and the bottom of the solid mass under it.

    The top is the LOWEST flat full-cell tile in the cell (a surface is at most
    0.75 thick; an upper deck or a wall-walk is a flat tile too, but higher).
    The bottom is where the run of solid full-cell pieces (surfaces and the
    fill blocks under them) that reaches that top begins.
    """
    tops: dict[tuple[int, int], float] = {}
    spans: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for p in placements:
        a = byid.get(p.asset_id)
        if a is None or a.kind == "prop":
            continue
        w, d, cells = _cells(a, p)
        if min(w, d) < 0.9 or a.size_y > 1.0 + 1e-6:
            continue
        for c in cells:
            spans.setdefault(c, []).append((p.y, p.y + a.size_y))
            if a.size_y <= 0.75:
                tops[c] = min(tops.get(c, math.inf), p.y + a.size_y)
    bottom = {}
    for c, top in tops.items():
        lo = top
        for y0, y1 in sorted(spans[c], key=lambda s: -s[1]):
            if y1 >= lo - 1e-6 and y0 < lo:
                lo = y0
        bottom[c] = lo
    return tops, bottom


def check(ground_placements, structure_placements, byid, tm, *,
          step: float = STREET_STEP * COURSE,
          edge: dict[tuple[int, int], float] | None = None) -> list[str]:
    """What is wrong with a terraced town, read off its geometry.

    * **gaps** -- a cell whose ground stands above a neighbour's but whose
      solid mass stops short of that neighbour's top: air you can see under
      the ground from the lower cell. At the map's edge the neighbour is the
      lowest ground on the map.
    * **walls off their floor** -- a building's lowest wall or corner piece on
      a perimeter cell not starting on that cell's ground: a shell floating
      over, or sunk into, its terrace.
    * **street steps** -- neighbouring street cells more than ``step`` apart.

    ``ground_placements`` is the landscape (surfaces, fill, dressing);
    ``structure_placements`` the shells, roofs and walls. Props are ignored.
    """
    from . import raster as R

    ground, bottom = ground_columns(ground_placements, byid)
    ground = {c: g for c, g in ground.items() if tm.inside(*c)}
    if not ground:
        return ["[FAIL] relief: no ground at all"]
    base = min(ground.values())

    gaps, worst = 0, 0.0
    for (x, z), g in ground.items():
        if tm.surface[z][x] in (R.WATER, R.PIER):
            continue
        # off the map: the lowest ground on it, or a board's ground (`edge`)
        need = min(ground.get(n, (edge or {}).get(n, base))
                   for n in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)))
        if bottom[(x, z)] > need + 1e-6:
            gaps += 1
            worst = max(worst, bottom[(x, z)] - need)

    foot: dict[tuple[int, int], float] = {}
    for p in structure_placements:
        a = byid.get(p.asset_id)
        if a is None or a.kind == "prop":
            continue
        w, d, cells = _cells(a, p)
        if min(w, d) < 0.9 or a.size_y > 1.0 + 1e-6:
            for c in cells:
                foot[c] = min(foot.get(c, math.inf), p.y)
    floating = sunk = 0
    for bid, edges in tm.perimeter.items():
        for c in {(x, z) for x, z, _ in edges}:
            if c in foot and c in ground:
                d = foot[c] - ground[c]
                if d > SHELL_SLOP:
                    floating += 1
                elif d < -SHELL_SLOP:
                    sunk += 1

    streets = {(x, z) for z in range(tm.depth) for x in range(tm.width)
               if tm.surface[z][x] in (R.STREET, R.LANE, R.PLAZA)}
    steep = 0
    for (x, z) in streets:
        for n in ((x + 1, z), (x, z + 1)):
            if n in streets and (x, z) in ground and n in ground:
                if abs(ground[(x, z)] - ground[n]) > step + 1e-6:
                    steep += 1

    # A wall is only a wall down to the ground: ground beside a building
    # standing over its floor buries the bottom of it.
    buried = 0
    for bid, edges in tm.perimeter.items():
        for x, z, side in edges:
            dx, dz = {"n": (0, -1), "s": (0, 1), "e": (1, 0), "w": (-1, 0)}[side]
            o = (x + dx, z + dz)
            if ((x, z) in ground and o in ground and tm.inside(*o)
                    and not tm.building[o[1]][o[0]]
                    and ground[o] - ground[(x, z)] > BURY_SLOP * COURSE + 1e-6):
                buried += 1

    # A door is only any use at the level of the ground outside it.
    sides = {"n": (0, -1), "s": (0, 1), "e": (1, 0), "w": (-1, 0)}
    doors = high_doors = 0
    for bid, edges in tm.doors.items():
        for x, z, side in edges:
            dx, dz = sides[side]
            out_c = (x + dx, z + dz)
            if (x, z) in ground and out_c in ground:
                doors += 1
                if abs(ground[(x, z)] - ground[out_c]) > step + 1e-6:
                    high_doors += 1

    off = floating + sunk
    return [
        f"{'[FAIL]' if gaps else '[ OK ]'} relief gaps: {gaps} cell(s) whose ground stops "
        f"short of a lower neighbour" + (f" (worst {worst:.2f} tiles)" if gaps else ""),
        f"{'[FAIL]' if off else '[ OK ]'} relief shells: {off} wall cell(s) off their "
        f"floor ({floating} floating, {sunk} sunk)",
        f"{'[FAIL]' if buried else '[ OK ]'} relief burial: {buried} wall face(s) with the "
        f"ground outside more than {BURY_SLOP * COURSE:.2f} tiles over the floor",
        f"{'[WARN]' if steep else '[ OK ]'} relief streets: {steep} street step(s) "
        f"over {step:.2f} tiles",
        f"{'[WARN]' if high_doors else '[ OK ]'} relief doors: {high_doors} of {doors} "
        f"door(s) more than {step:.2f} tiles off the ground outside",
    ]
