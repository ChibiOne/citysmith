"""Roads over water become bridges or causeways, never paving on nothing."""

from citysmith import raster as R


def _lake(width: int = 30, depth: int = 30) -> R.TileMap:
    tm = R.TileMap.blank(width, depth, "Test")
    for z in range(depth):
        for x in range(width):
            tm.surface[z][x] = R.WATER
    return tm


def _road(tm: R.TileMap, cells) -> set:
    for x, z in cells:
        tm.surface[z][x] = R.STREET
    return set(cells)


def test_a_straight_crossing_is_decked_as_a_bridge():
    tm = _lake()
    crossed = _road(tm, [(x, z) for x in range(5, 25) for z in (14, 15)])
    R._shape_crossings(tm, crossed)
    assert all(tm.surface[z][x] == R.PIER for x, z in crossed)
    assert tm.surface[13][10] == R.WATER, "a bridge leaves the water either side alone"


def test_a_road_running_along_the_water_is_banked_up_as_a_causeway():
    tm = _lake()
    # a two-wide road on the diagonal, 20 tiles each way: Watabou's village road
    diagonal = [(i + d, i) for i in range(4, 24) for d in (0, 1)]
    crossed = _road(tm, diagonal)
    R._shape_crossings(tm, crossed)
    assert all(tm.surface[z][x] == R.STREET for x, z in crossed)
    assert not any(tm.surface[z][x] == R.PIER for z in range(30) for x in range(30))
    for x, z in crossed:
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                assert tm.surface[z + dz][x + dx] != R.WATER, "the bank holds the road off the water"


def test_an_l_shaped_crossing_is_not_mistaken_for_a_straight_bridge():
    tm = _lake()
    # a four-wide road 15 tiles east, then a knee turning south: the knee's cells
    # used to count as road width (cells / length), so the bend read as straight
    leg = [(x, z) for x in range(5, 20) for z in range(10, 14)]
    knee = [(x, z) for x in range(16, 20) for z in range(14, 16)]
    crossed = _road(tm, leg + knee)
    R._shape_crossings(tm, crossed)
    assert not any(tm.surface[z][x] == R.PIER for x, z in crossed)
    assert all(tm.surface[z][x] == R.STREET for x, z in crossed)


def test_a_short_diagonal_hop_is_still_a_bridge():
    tm = _lake()
    crossed = _road(tm, [(10 + i, 10 + i) for i in range(5)] + [(11 + i, 10 + i) for i in range(5)])
    R._shape_crossings(tm, crossed)
    assert all(tm.surface[z][x] == R.PIER for x, z in crossed)
