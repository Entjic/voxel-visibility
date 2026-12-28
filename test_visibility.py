"""Scenes whose visible set is known in closed form, for the reference and for every algorithm."""
import itertools

import numpy as np
import pytest

import harness
import report
import reference
import scenes
import scoring

EMPTY, CUBE, BOTTOM_SLAB, HALF_X, PLATE, STAIR_X, STAIR_Z, CARPET = range(8)
SHAPES = [
    [],
    [[0, 0, 0, 1, 1, 1]],
    [[0, 0, 0, 1, 0.5, 1]],
    [[0, 0, 0, 0.5, 1, 1]],
    [[0, 0, 0.4, 1, 1, 0.6]],
    [[0, 0, 0, 1, 0.5, 1], [0.5, 0.5, 0, 1, 1, 1]],
    [[0, 0, 0, 1, 0.5, 1], [0, 0.5, 0.5, 1, 1, 1]],
    [[0, 0, 0, 1, 0.0625, 1]],
]
SETTLE = [{}] * 9


class Builder:
    def __init__(self, dims, fill=EMPTY):
        self.dims = dims
        self.grid = np.full(dims, fill, np.uint8)

    def index(self, x, y, z):
        return x + self.dims[0] * (z + self.dims[2] * y)

    def scene(self, *salvos):
        return scenes.assemble("test", SHAPES, self.grid, salvos, scored=np.ones(self.grid.size, bool))


def room(size=7):
    b = Builder((size,) * 3, CUBE)
    b.grid[1:-1, 1:-1, 1:-1] = EMPTY
    return b


def interior(b):
    inside = np.zeros(b.dims, bool)
    inside[1:-1, 1:-1, 1:-1] = True
    return scenes.flat(inside)


def visible(scene, grid=None):
    grid = scene.shape_id if grid is None else grid
    return reference.search(scene.dims, SHAPES, grid, np.arange(len(grid)), 100_000)


def volume(b, predicate):
    out = np.zeros(b.dims, bool)
    for c in itertools.product(*map(range, b.dims)):
        out[c] = predicate(*c)
    return scenes.flat(out)


def on_surface(b):
    return ~interior(b)


def check_reference(scene, expected, families=20000):
    hits = reference.expose(scene.dims, SHAPES, scene.shape_id, families)
    assert not (hits.astype(bool) & ~expected).any()
    np.testing.assert_array_equal(visible(scene), expected)
    assert not (reference.sealed(scene.dims, SHAPES, scene.shape_id) & expected).any()


def hole_room():
    b = room()
    b.grid[3, 3, 0] = EMPTY
    return b


def hole_answer(b):
    return volume(b, lambda x, y, z: not all(0 < c < 6 for c in (x, y, z)) or max(abs(x - 3), abs(y - 3)) <= z)


def bent_tunnel():
    b = Builder((9, 9, 9), CUBE)
    b.grid[4, 4, 0:5] = EMPTY
    b.grid[4:8, 4, 4] = EMPTY
    return b


def bent_answer(b):
    sides = {(4 + dx, 4 + dy, z) for z in range(5) for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))}
    seen = sides | {(4, 4, 5), (5, 5, 4), (5, 3, 4), (5, 4, 5)}
    return volume(b, lambda *c: min(c) == 0 or max(c) == 8 or c in seen)


def test_empty_box_is_fully_visible():
    b = Builder((5, 4, 6))
    assert (reference.expose(b.dims, SHAPES, b.scene().shape_id, 500) == 500).all()


def test_solid_cube_shows_its_surface():
    b = Builder((6, 5, 7), CUBE)
    check_reference(b.scene(), on_surface(b))
    assert reference.sealed(b.dims, SHAPES, b.scene().shape_id).sum() == 4 * 3 * 5


def test_closed_room_hides_its_inside():
    b = room()
    check_reference(b.scene(), on_surface(b))
    np.testing.assert_array_equal(reference.sealed(b.dims, SHAPES, b.scene().shape_id), interior(b))


def test_one_cell_hole():
    b = hole_room()
    check_reference(b.scene(), hole_answer(b))


def test_bent_tunnel():
    b = bent_tunnel()
    check_reference(b.scene(), bent_answer(b))


@pytest.mark.parametrize("window,opens", [(BOTTOM_SLAB, True), (HALF_X, True), (STAIR_X, True), (CARPET, True),
                                          (PLATE, False), (STAIR_Z, False), (CUBE, False)])
def test_window_of_partial_shape(window, opens):
    b = room()
    b.grid[3, 3, 0] = window
    assert visible(b.scene())[b.index(3, 3, 3)] == opens


def test_plate_is_invisible_but_not_provable():
    b = room()
    b.grid[3, 3, 0] = PLATE
    grid = b.scene().shape_id
    assert not reference.sealed(b.dims, SHAPES, grid)[b.index(3, 3, 3)]
    b.grid[3, 3, 0] = STAIR_Z
    assert reference.sealed(b.dims, SHAPES, b.scene().shape_id)[b.index(3, 3, 3)]


def test_slab_floor_in_a_shaft_hides_what_is_below():
    b = Builder((5, 7, 5), CUBE)
    b.grid[2, 1:7, 2] = EMPTY
    b.grid[2, 4, 2] = CARPET
    seen = visible(b.scene())
    assert seen[b.index(2, 4, 2)] and seen[b.index(1, 4, 2)]
    assert not seen[[b.index(2, y, 2) for y in (1, 2, 3)]].any()


def test_shaft_exposure_matches_closed_form():
    families = 400_000
    b = Builder((3, 3, 8), CUBE)
    b.grid[1, 1, 0:7] = EMPTY
    hits = reference.expose(b.dims, SHAPES, b.scene().shape_id, families)
    for depth in range(1, 7):
        mu = 1 / (24 * depth ** 2)
        assert abs(hits[b.index(1, 1, depth)] - families * mu) < 5 * np.sqrt(families * mu)
    b.grid[1, 1, 0] = HALF_X
    hits = reference.expose(b.dims, SHAPES, b.scene().shape_id, families)
    assert abs(hits[b.index(1, 1, 1)] - families / 96) < 5 * np.sqrt(families / 96)


def test_scoring_counts_misses_and_proven_leaks():
    b = room()
    scene = b.scene()
    everything, nothing = np.ones(scene.cells, bool), np.zeros(scene.cells, bool)
    truth = scoring.Truth(scene, 5000, cache=False)
    leak = scoring.score(scene, [everything], truth=truth)[0]
    assert (leak["proven_invisible"], leak["unresolved"], leak["missed"]) == (125, 0, 0)
    miss = scoring.score(scene, [nothing], truth=truth)[0]
    assert miss["missed"] == miss["required"] == 7 ** 3 - 125 and miss["missed_exposure"] == 1


def test_scoring_leaves_unprovable_leaks_unresolved():
    b = room()
    b.grid[3, 3, 0] = PLATE
    scene = b.scene()
    row = scoring.score(scene, [np.ones(scene.cells, bool)], truth=scoring.Truth(scene, 5000, cache=False),
                        budget=2000, deep=False)[0]
    assert row["proven_invisible"] == 0 and row["unresolved"] == 125


def test_scoring_reports_cells_shown_before_the_wall_opened():
    b = room()
    scene = b.scene([{(1, 1, 1): CUBE}, {(3, 3, 0): EMPTY}])
    truth = scoring.Truth(scene, 5000, cache=False)
    shown = np.ones(scene.cells, bool)
    born = np.where(interior(b), 1, 0).astype(np.int32)
    row = scoring.score(scene, [on_surface(b), shown], [born, born], truth=truth)[1]
    assert row["proven_invisible"] == 125


def test_cumulative_rule_in_truth():
    b = room()
    b.grid[3, 3, 3] = CUBE
    scene = b.scene([{(3, 3, 0): EMPTY}], [{(3, 3, 0): CUBE}], [{(3, 3, 3): BOTTOM_SLAB}])
    truth = scoring.Truth(scene, 5000, cache=False)
    middle, back = b.index(3, 3, 3), b.index(3, 3, 5)
    assert [r[middle] > 0 for r in truth.required] == [False, True, True, False]
    assert truth.required[1][back] == truth.required[2][back]


@pytest.fixture(scope="module", params=harness.NAMES)
def Algo(request):
    return harness.load_algo(request.param)


TOLERATED = {"algos.lines": 2, "algos.beams": 2}  # these two have no bound near mu = 1e-3, see README


def judge(Algo, scene, families=20000):
    _, _, masks, borns, witness = harness.execute(Algo, scene)
    rows = scoring.score(scene, masks, borns, truth=scoring.Truth(scene, families, cache=False), witness=witness)
    for row in rows:
        assert row["missed_by_mu"]["mu>=1e-2"] == 0
        assert row["missed_by_mu"]["1e-3..1e-2"] <= TOLERATED.get(Algo.__module__, 0)
        assert row["proven_invisible"] == row["unresolved"] == row["early"] == 0, row
    return masks


def broken(Algo, **behaviour):
    return type("Broken", (Algo,), behaviour)


def test_judge_rejects_broken_algos():
    Baseline = harness.load_algo("resolve")
    blind = broken(Baseline, step=lambda self, cells, new: np.zeros(0, np.int64))
    glassy = broken(Baseline, __init__=lambda self, dims, shapes, ids, seed=0: Baseline.__init__(
        self, dims, shapes, np.where(ids > 1, 0, ids).astype(np.uint8), seed))
    opened, plated = room(), room()
    plated.grid[3, 3, 0] = STAIR_Z
    judge(Baseline, opened.scene([{(3, 3, 0): EMPTY}] + SETTLE))
    with pytest.raises(AssertionError):
        judge(blind, opened.scene([{(3, 3, 0): EMPTY}] + SETTLE))
    judge(Baseline, plated.scene())
    with pytest.raises(AssertionError):
        judge(glassy, plated.scene())


def algo_scenes():
    solid = Builder((6, 5, 7), CUBE)
    slab_window, stair_window = room(), room()
    slab_window.grid[3, 3, 0], stair_window.grid[3, 3, 0] = BOTTOM_SLAB, STAIR_X
    return dict(empty=Builder((5, 4, 6)), solid=solid, closed=room(), hole=hole_room(), bent=bent_tunnel(),
                slab=slab_window, stair=stair_window)


@pytest.mark.parametrize("name", list(algo_scenes()))
def test_algo_static(Algo, name):
    judge(Algo, algo_scenes()[name].scene())


def test_algo_opening_a_wall(Algo):
    b = room()
    b.grid[3, 3, 5] = CUBE
    masks = judge(Algo, b.scene([{(3, 3, 0): EMPTY}] + SETTLE))
    target = b.index(3, 3, 5)
    assert not masks[0][target] and masks[1][target]


def test_algo_opening_a_partial_shape(Algo):
    b = room()
    b.grid[3, 3, 0] = PLATE
    b.grid[3, 3, 1] = BOTTOM_SLAB
    masks = judge(Algo, b.scene([{(3, 3, 0): EMPTY}] + SETTLE, [{(3, 3, 1): EMPTY}] + SETTLE))
    target = b.index(3, 3, 6 - 1)
    assert not masks[0][target] and masks[1][target] and masks[2][target]


def test_algo_keeps_cells_that_are_covered_again(Algo):
    b = room()
    b.grid[3, 3, 5] = CUBE
    masks = judge(Algo, b.scene([{(3, 3, 0): EMPTY}] + SETTLE, [{(3, 3, 0): CUBE}] + SETTLE,
                                [{(3, 3, 5): BOTTOM_SLAB}] + SETTLE))
    target = b.index(3, 3, 5)
    assert [bool(m[target]) for m in masks] == [False, True, True, False]


@pytest.mark.parametrize("seed", range(4))
def test_algo_random_scene_with_removals(Algo, seed):
    rng = np.random.default_rng(seed)
    b = Builder((11, 6, 8))
    b.grid = rng.choice(len(SHAPES), b.dims, p=[0.25, 0.5] + [0.25 / 6] * 6).astype(np.uint8)
    solid = rng.permutation(np.argwhere(b.grid))
    salvos = [[{tuple(c): EMPTY for c in solid[i * 15 + t * 5:i * 15 + t * 5 + 5]} for t in range(3)] + SETTLE for i in range(3)]
    judge(Algo, b.scene(*salvos))


def entry(update_ms, missed=0, leaks=0):
    return dict(update_ms=update_ms, worst_step_ms=1, worst_flush_ms=0, memory_mb=1, lasting=10**6, lasting_missed=missed,
                brief=0, brief_missed=0, leaks=leaks, unresolved=0)


def test_ranking_puts_leaky_and_incomplete_entries_last():
    algos = dict(resolve=entry(100), good=entry(10), leaky=entry(1, leaks=1), blind=entry(1, missed=101), edge=entry(20, missed=100))
    ranks = report.ranking({"a/salvo": dict(algos=algos), "b/salvo": dict(algos=algos)})
    assert [r["algo"] for r in ranks if r["valid"]] == ["good", "edge", "resolve"]
    assert ranks[0]["speedup"] == pytest.approx(10)


def test_instances_differ_but_are_reproducible():
    first, again, other = (scenes.load("hull-4k/salvo", instance) for instance in (0, 0, 1))
    assert (first.shape_id == again.shape_id).all() and (first.shape_id != other.shape_id).any()
