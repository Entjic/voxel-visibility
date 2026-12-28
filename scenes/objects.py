"""What is looked at. An object is (shapes, volume): volume[x, y, z] indexes shapes, y points up."""
import json
from pathlib import Path

import numpy as np

EMPTY, CUBE = 0, 1
BUILT = Path(__file__).with_name("built")


def _blocks():
    slab, top = [0, 0, 0, 1, .5, 1], [0, .5, 0, 1, 1, 1]
    quarters = [[0, .5, 0, .5, 1, .5], [.5, .5, 0, 1, 1, .5], [0, .5, .5, .5, 1, 1], [.5, .5, .5, 1, 1, 1]]
    halves = [[0, .5, 0, .5, 1, 1], [.5, .5, 0, 1, 1, 1], [0, .5, 0, 1, 1, .5], [0, .5, .5, 1, 1, 1]]
    plates = [[0, 0, 0, 1, h / 16, 1] for h in (1, 2, 14)]
    panes = [[.4375, 0, 0, .5625, 1, 1], [0, 0, .4375, 1, 1, .5625]]
    post = [.375, 0, .375, .625, 1, .625]
    return [[], [[0, 0, 0, 1, 1, 1]], [slab], [top], *([slab, h] for h in halves + quarters), *([b] for b in plates + panes),
            [post], [post, [0, .375, .4375, 1, .9375, .5625]]]


BLOCKS = _blocks()
BOTTOM_SLAB, TOP_SLAB, PANE_X, PANE_Z = 2, 3, 15, 16


def _depth(dims):
    """Distance of each cell from the surface of the box, 0 on the surface."""
    axes = np.meshgrid(*(np.minimum(np.arange(n), np.arange(n)[::-1]) for n in dims), indexing="ij")
    return np.minimum.reduce(axes)


def _random_blocks(rng, dims, partial):
    return np.where(rng.random(dims) < partial, rng.integers(2, len(BLOCKS), dims), CUBE)


def built(name):
    """A machine built by players."""
    with np.load(BUILT / f"{name}.npz") as f:
        return json.loads(str(f["shapes"])), f["volume"]


def hull(rng, dims, room=8):
    """Rounded hull with decks and bulkheads every `room` cells; the compartments are empty, cluttered or packed."""
    axes = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
    inside = sum(np.abs((a - (n - 1) / 2) / (n / 2)) ** 4 for a, n in zip(axes, dims)) < 1
    padded = np.pad(inside, 2)
    core = np.logical_and.reduce([np.roll(padded, s, a) for a in range(3) for s in (-2, 2)])[2:-2, 2:-2, 2:-2]
    walls = np.logical_or.reduce([a % room == room // 2 for a in axes])
    compartment = sum((a + room - room // 2) // room * k for a, k in zip(axes, (1, 101, 10007)))
    ids, which = np.unique(compartment, return_inverse=True)
    density = rng.choice([0, .35, .8], len(ids), p=[.2, .3, .5])[which].reshape(dims)
    solid = inside & (~core | walls | (rng.random(dims) < density))
    solid &= ~(walls & core & (rng.random(dims) < .04))
    return BLOCKS, np.where(solid, _random_blocks(rng, dims, .12), EMPTY)


def solid(rng, dims):
    """Nothing but cubes: only craters ever show."""
    return BLOCKS, np.ones(dims)


def shell(rng, dims):
    """Thin wall around a nearly empty inside: one hole reveals cells everywhere."""
    clutter = (rng.random(dims) < .06) * _random_blocks(rng, dims, .3)
    return BLOCKS, np.where(_depth(dims) == 0, CUBE, clutter)


def foam(rng, dims):
    """Independent random cubes: sight lines of every length and countless tiny openings."""
    return BLOCKS, (rng.random(dims) < .4) * CUBE


def rubble(rng, dims, kinds=100):
    """Mostly partial cells, drawn from 100 random unions of one to three boxes."""
    shapes = BLOCKS[:2]
    for _ in range(kinds):
        corners = np.sort(rng.integers(0, 17, (rng.integers(1, 4), 2, 3)), axis=1)
        corners[:, 1] = np.maximum(corners[:, 1], corners[:, 0] + 1)
        corners -= np.maximum(corners[:, 1:] - 16, 0)
        shapes = shapes + [(corners.reshape(-1, 6) / 16).tolist()]
    kind = rng.choice(3, dims, p=[.2, .2, .6])
    return shapes, np.where(kind == 2, rng.integers(2, len(shapes), dims), kind)


def louvres(rng, dims):
    """Nested walls of slabs and panes: what lies between them shows only at grazing angles."""
    depth = _depth(dims)
    upright = np.indices(dims)[0] % (dims[0] - 1) != 0
    slats = [np.full(dims, BOTTOM_SLAB), np.full(dims, TOP_SLAB), np.where(upright, PANE_X, PANE_Z)]
    volume = np.where(rng.random(dims) < .15, CUBE, EMPTY)
    for i, d in enumerate(range(0, min(dims) // 2, 3)):
        volume = np.where(depth == d, slats[i % 3], volume)
    lids = np.isin(np.indices(dims)[1], (0, dims[1] - 1))
    return BLOCKS, np.where(lids, CUBE, volume)


def shafts(rng, dims, count=60):
    """Solid, with chambers at the end of straight one-cell shafts: exposure falls with the square of the depth."""
    volume = np.ones(dims)
    for _ in range(count):
        axis, side = rng.integers(3), rng.integers(2)
        at = np.array([rng.integers(3, n - 3) for n in dims])
        way = [slice(c, c + 1) for c in at]
        way[axis] = slice(at[axis], None) if side else slice(0, at[axis] + 1)
        volume[tuple(way)] = EMPTY
        volume[tuple(slice(c - 1, c + 2) for c in at)] = EMPTY
    return BLOCKS, volume


def maze(rng, dims):
    """Winding one-cell corridors with a few entrances: most candidates turn out to be hidden."""
    volume = np.ones(dims)
    rooms = [(n - 1) // 2 for n in dims]
    start = tuple(r // 2 for r in rooms)
    seen, stack = {start}, [start]
    volume[tuple(2 * c + 1 for c in start)] = EMPTY
    while stack:
        at = stack[-1]
        ways = [tuple(c + (s if i == a else 0) for i, c in enumerate(at)) for a in range(3) for s in (-1, 1)]
        ways = [w for w in ways if w not in seen and all(0 <= c < r for c, r in zip(w, rooms))]
        if not ways:
            stack.pop()
            continue
        to = ways[rng.integers(len(ways))]
        volume[tuple(a + b + 1 for a, b in zip(at, to))] = volume[tuple(2 * c + 1 for c in to)] = EMPTY
        seen.add(to)
        stack.append(to)
    inner = _depth(dims) > 0
    volume[inner & (rng.random(dims) < .03)] = EMPTY
    volume[~inner & (rng.random(dims) < .03)] = EMPTY
    return BLOCKS, volume
