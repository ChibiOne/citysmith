"""A town on sloping ground: terraces, foundations and streets that can be walked.

`citysmith/relief.py` takes a height field and gives every cell a whole number
of courses; the build lifts the structure onto it and fills every face a step
exposes. These pin the rules that make the result walkable and solid, on a
small town laid across a slope far steeper than any Azgaar burg (the
steepest tried, rises 1.2 ft per 5-ft tile; this one rises 5).
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from citysmith import raster as R
from citysmith import relief as RL
from citysmith.build import LANDSCAPE, STRUCTURE, Builder, build_from_tilemap, place_tile
from citysmith.catalog import load_or_build
from citysmith.layout import Layout, LayoutBuilding
from citysmith.palette import MEDIEVAL, Palette


def _real() -> Palette:
    return Palette(load_or_build(), MEDIEVAL)


def _town() -> R.TileMap:
    """Four houses on the north side of an east-west street, a plaza at its end."""
    layout = Layout(name="slope")
    layout.width, layout.depth = 60.0, 40.0
    for i in range(4):
        x = 6 + i * 10
        layout.buildings.append(LayoutBuilding(
            id=f"house-{i + 1:04d}",
            ring=[(x, 12), (x + 6, 12), (x + 6, 18), (x, 18)],
            kind="house", floors=1,
        ))
    tm = R.rasterize(layout)
    for x in range(2, 52):
        for z in (19, 20):
            tm.surface[z][x] = R.STREET
            tm.street_class[z][x] = R.CART_ROAD
    for x in range(52, 58):
        for z in range(16, 24):
            tm.surface[z][x] = R.PLAZA
    # every house opens onto the street
    for bid, cells in _footprints(tm).items():
        x = min(cx for cx, _ in cells) + 2
        z = max(cz for _, cz in cells)
        tm.doors[bid] = [(x, z, "s")]
    return tm


def _footprints(tm):
    out: dict[str, set] = {}
    for z in range(tm.depth):
        for x in range(tm.width):
            if tm.building[z][x]:
                out.setdefault(tm.building[z][x], set()).add((x, z))
    return out


def _slope(tm, ft_per_tile: float = 5.0) -> list[list[float]]:
    """Ground rising to the east."""
    return [[100.0 + x * ft_per_tile for x in range(tm.width)] for _ in range(tm.depth)]


def _ways(tm):
    return {(x, z) for z in range(tm.depth) for x in range(tm.width)
            if tm.surface[z][x] in (R.STREET, R.PLAZA)}


def test_no_street_cell_stands_more_than_a_course_above_the_next():
    tm = _town()
    rel = RL.plan(tm, _slope(tm))
    ways = _ways(tm)
    for x, z in ways:
        for n in ((x + 1, z), (x, z + 1)):
            if n in ways:
                assert abs(rel.level[(x, z)] - rel.level[n]) <= RL.STREET_STEP


def test_a_plaza_is_level():
    tm = _town()
    rel = RL.plan(tm, _slope(tm))
    plaza = {rel.level[(x, z)] for x in range(52, 58) for z in range(16, 24)}
    assert len(plaza) == 1


def test_a_house_stands_on_one_terrace_with_its_door_at_the_street():
    tm = _town()
    rel = RL.plan(tm, _slope(tm, 1.0))
    sides = {"s": (0, 1)}
    for bid, cells in _footprints(tm).items():
        assert {rel.level[c] for c in cells} == {rel.building[bid]}
        (x, z, side), = tm.doors[bid]
        dx, dz = sides[side]
        assert rel.building[bid] == rel.level[(x + dx, z + dz)]


def test_the_yard_is_levelled_to_its_house():
    tm = _town()
    rel = RL.plan(tm, _slope(tm))
    for bid, cells in _footprints(tm).items():
        x0 = min(x for x, _ in cells)
        z0 = min(z for _, z in cells)
        # the cell behind the house, one in, is open ground and is the yard
        assert rel.level[(x0 + 1, z0 - 1)] == rel.building[bid]


def test_a_terraced_town_has_no_gaps_no_floating_shells_and_walkable_streets():
    tm = _town()
    rel = RL.plan(tm, _slope(tm))
    assert max(rel.level.values()) >= 40, "the slope has to be steep enough to matter"
    b = build_from_tilemap(tm, _real(), storeys=2, relief=rel)
    land = [p for p, layer in zip(b.placements, b.layer_of) if layer == LANDSCAPE]
    built = [p for p, layer in zip(b.placements, b.layer_of) if layer == STRUCTURE]
    report = RL.check(land, built, b.byid, tm)
    gaps, shells, buried, streets, doors = report
    assert gaps.startswith("[ OK ]"), gaps
    assert shells.startswith("[ OK ]"), shells
    assert buried.startswith("[ OK ]"), buried
    assert streets.startswith("[ OK ]"), streets
    assert doors.startswith("[ OK ]"), doors
    assert b.relief_fill > 0


def test_the_check_sees_a_gap():
    """The checker is only worth anything if it fails a step with air under it."""
    tm = R.TileMap.blank(3, 1, "gap")
    palette = _real()
    grass = palette.require("ground")
    b = Builder(palette, 0)
    b.add(place_tile(grass, 0, 0, 0.0))
    b.add(place_tile(grass, 1, 0, 2.0))       # a cell two tiles up, nothing under it
    b.add(place_tile(grass, 2, 0, 0.0))
    gaps = RL.check(b.placements, [], b.byid, tm)[0]
    assert gaps.startswith("[FAIL]"), gaps


def test_clear_cells_takes_a_height_per_cell():
    palette = _real()
    grass = palette.require("ground")
    b = Builder(palette, 0)
    b.add(place_tile(grass, 0, 0, 0.0))
    b.add(place_tile(grass, 1, 0, 2.0))
    b.clear_cells({(0, 0), (1, 0)}, below={(0, 0): 0.51, (1, 0): 0.51})
    assert [(p.x, p.y) for p in b.placements] == [(1.0, 2.0)], \
        "only the cell whose own ground is under its limit is cleared"


def test_the_ground_file_is_centred_on_the_town(tmp_path):
    tm = R.TileMap.blank(4, 2, "centre")
    # a 6x4 grid one cell wider each side: the town takes its middle
    feet = [z * 100 + x for z in range(4) for x in range(6)]
    path = tmp_path / "ground.json"
    path.write_text(json.dumps({"width": 6, "depth": 4, "feet": feet}))
    rows = RL.load_ground(path, tm)
    assert rows == [[101, 102, 103, 104], [201, 202, 203, 204]]


def test_no_house_is_sunk_beside_a_lane_that_climbed_past_it():
    """The "half-houses": a lane smoothed uphill past a house left it a
    tile under the cobbles. A house stands at most a course below any way
    beside it, and no yard beside it stands above its floor."""
    tm = _town()
    # the ground under the houses dips, the street beside them does not
    feet = [[100.0 + x * 5.0 - (40.0 if 10 <= z <= 18 else 0.0) for x in range(tm.width)]
            for z in range(tm.depth)]
    rel = RL.plan(tm, feet)
    for bid, cells in _footprints(tm).items():
        for x, z in cells:
            for m in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)):
                if m in cells or not tm.inside(*m) or tm.building[m[1]][m[0]]:
                    continue
                limit = RL.BURY_SLOP if m in _ways(tm) else 0
                assert rel.level[m] - rel.building[bid] <= limit, (bid, m)


def test_a_datum_puts_the_ground_at_absolute_heights():
    """A slice laid into a battle map stands at the board's heights, not its own."""
    tm = R.TileMap.blank(4, 2, "datum")
    feet = [[110.0] * 4, [110.0] * 4]
    rel = RL.plan(tm, feet, datum_ft=100.0)
    # 10 ft over the datum is two tiles: eight courses, and nothing renormalised to zero
    assert set(rel.level.values()) == {8}


def test_a_board_slice_fills_its_edge_down_to_the_board_and_has_no_fringe():
    tm = _town()
    rel = RL.plan(tm, _slope(tm, 1.0), datum_ft=100.0)
    low = 0.25
    rel.edge = {(x, z): low for x in range(-1, tm.width + 1) for z in range(-1, tm.depth + 1)
                if not tm.inside(x, z)}
    b = build_from_tilemap(tm, _real(), storeys=2, relief=rel)
    land = [p for p, layer in zip(b.placements, b.layer_of) if layer == LANDSCAPE]
    top, bottom = RL.ground_columns(land, b.byid)
    edge_cells = [(x, z) for x in (0, tm.width - 1) for z in range(tm.depth)]
    assert all((x, z) in top for x, z in edge_cells), "no ragged bites in a slice"
    assert all(bottom[c] <= low + 1e-6 for c in edge_cells), "the edge goes down to the board's ground"
    built = [p for p, layer in zip(b.placements, b.layer_of) if layer == STRUCTURE]
    assert RL.check(land, built, b.byid, tm, edge=rel.edge)[0].startswith("[ OK ]")


def _shops() -> R.TileMap:
    """`_town`'s street, its houses two-storey shops: buildings that get a porch over the door."""
    layout = Layout(name="slope-shops")
    layout.width, layout.depth = 60.0, 40.0
    for i in range(4):
        x = 6 + i * 10
        layout.buildings.append(LayoutBuilding(
            id=f"shop-{i + 1:04d}",
            ring=[(x, 12), (x + 6, 12), (x + 6, 18), (x, 18)],
            kind="shop", floors=2,
        ))
    tm = R.rasterize(layout)
    for x in range(2, 52):
        for z in (19, 20):
            tm.surface[z][x] = R.STREET
            tm.street_class[z][x] = R.CART_ROAD
    for bid, cells in _footprints(tm).items():
        x = min(cx for cx, _ in cells) + 2
        z = max(cz for _, cz in cells)
        tm.doors[bid] = [(x, z, "s")]
        tm.floors[bid] = 3  # a porch needs a storey above it (frontage may take one away)
    return tm


def test_a_porch_hood_sits_on_its_door_on_a_slope():
    """The hood's low edge is the top of the door it shelters, on whatever terrace its building stands.

    It used to seat 2.5 tiles above the street in front -- half a tile over the door on flat ground, and
    on a slope as far off again as the door's terrace was from the street (seen in game on a hillside city: hoods
    halfway up the front of the house).
    """
    from citysmith.build import cell_of

    tm = _shops()
    rel = RL.plan(tm, _slope(tm))
    b = build_from_tilemap(tm, _real(), storeys=3, relief=rel)
    sides = {"s": (0, 1)}
    seen = 0
    for bid, ((x, z, side),) in tm.doors.items():
        dx, dz = sides[side]
        mine = [(p, b.byid[p.asset_id]) for p, g in zip(b.placements, b.group_of) if g == bid]
        door = [(p, a) for p, a in mine if "door" in a.name.lower() and cell_of(p, a) == (x, z)]
        hood = [(p, a) for p, a in mine if "roof" in (a.name + " " + str(getattr(a, "group_tag", ""))).lower()
                and cell_of(p, a) == (x + dx, z + dz)]
        assert door, f"{bid}: no door at {x},{z}"
        assert len(hood) == 1, f"{bid}: {len(hood)} hoods outside the door"
        (dp, da), (hp, _) = door[0], hood[0]
        assert abs(hp.y - (dp.y + da.size_y)) < 0.05, f"{bid}: hood at {hp.y}, door top at {dp.y + da.size_y}"
        seen += 1
    assert seen == 4
    assert len({rel.building[bid] for bid in tm.doors}) > 1, "the shops have to stand on different terraces to prove it"
