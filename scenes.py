"""Generated scenes: a compartmented hull that is shot open. Cell (x, y, z) has index x + X * (z + Z * y); y points up."""
from dataclasses import dataclass

import numpy as np

EMPTY, CUBE = 0, 1


def _shapes():
    slab, top = [0, 0, 0, 1, .5, 1], [0, .5, 0, 1, 1, 1]
    quarters = [[0, .5, 0, .5, 1, .5], [.5, .5, 0, 1, 1, .5], [0, .5, .5, .5, 1, 1], [.5, .5, .5, 1, 1, 1]]
    stairs = [[slab, [0, .5, 0, .5, 1, 1]], [slab, [.5, .5, 0, 1, 1, 1]], [slab, [0, .5, 0, 1, 1, .5]], [slab, [0, .5, .5, 1, 1, 1]]]
    corners = [[slab, q] for q in quarters]
    plates = [[[0, 0, 0, 1, h / 16, 1]] for h in (1, 2, 14)]
    panes = [[[.4375, 0, 0, .5625, 1, 1]], [[0, 0, .4375, 1, 1, .5625]]]
    post = [[.375, 0, .375, .625, 1, .625]]
    fence = [post[0], [0, .375, .4375, 1, .9375, .5625]]
    return [[], [[0, 0, 0, 1, 1, 1]], [slab], [top], *stairs, *corners, *plates, *panes, post, fence]


SHAPES = _shapes()


@dataclass
class Scene:
    name: str
    dims: tuple
    shapes: list
    shape_id: np.ndarray
    scored: np.ndarray
    salvos: list

    @property
    def cells(self):
        return int(np.prod(self.dims))


def _flat(volume):
    return np.ascontiguousarray(volume.transpose(1, 2, 0)).ravel()


def _hull(dims, room, rng):
    """Superellipsoid shell with decks and bulkheads every `room` cells; compartments are cluttered, some stay open."""
    axes = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
    radius = sum(np.abs((a - (n - 1) / 2) / (n / 2)) ** 4 for a, n in zip(axes, dims))
    inside = radius < 1
    padded = np.pad(inside, 2)
    core = np.logical_and.reduce([np.roll(padded, s, a) for a in range(3) for s in (-2, 2)])[2:-2, 2:-2, 2:-2]
    walls = np.logical_or.reduce([a % room == room // 2 for a in axes])
    compartment = sum((a + room - room // 2) // room * k for a, k in zip(axes, (1, 101, 10007)))
    ids, which = np.unique(compartment, return_inverse=True)
    density = rng.choice([0, .35, .8], len(ids), p=[.2, .3, .5])[which].reshape(dims)
    solid = inside & (~core | walls | (rng.random(dims) < density))
    solid &= ~(walls & core & (rng.random(dims) < .04))
    partial = rng.integers(2, len(SHAPES), dims)
    return np.where(solid, np.where(rng.random(dims) < .12, partial, CUBE), EMPTY).astype(np.uint8)


def _salvo(volume, rng, ticks=10, volleys=8, blasts=12):
    """Blasts land on the first cell a shot hits, so later ones dig deeper. Mutates volume, returns the cells per tick."""
    dims = np.array(volume.shape)
    axis, side = rng.choice([0, 2]), rng.integers(2)
    aim, spread = rng.uniform(.25, .75, 3) * dims, dims.min() / 9
    index = _index(dims)
    batches = []
    for tick in range(ticks):
        removed = []
        for _ in range(blasts if tick < volleys else 0):
            at = np.clip(np.rint(rng.normal(aim, spread)), 0, dims - 1).astype(int)
            shot = [slice(c, c + 1) for c in at]
            shot[axis] = slice(None)
            hit = np.flatnonzero(volume[tuple(shot)])
            if not len(hit):
                continue
            at[axis] = hit[-1] if side else hit[0]
            reach = rng.uniform(1.5, 2.8)
            lo, hi = np.maximum(at - 3, 0), np.minimum(at + 4, dims)
            block = np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
            block = block[np.linalg.norm(block - at, axis=1) < reach * rng.uniform(.8, 1.1, len(block))]
            block = block[volume[tuple(block.T)] != EMPTY]
            volume[tuple(block.T)] = EMPTY
            removed.append(index(block))
        batches.append(np.concatenate(removed) if removed else np.zeros(0, np.int64))
    return [(cells, np.zeros(len(cells), np.uint8)) for cells in batches]


def _index(dims):
    return lambda c: (c[:, 0] + dims[0] * (c[:, 2] + dims[2] * c[:, 1])).astype(np.int64)


SIZES = {"small": ((23, 23, 23), 7), "medium": ((45, 32, 35), 7), "large": ((67, 41, 47), 8)}


def load(name, salvos=6):
    dims, room = SIZES[name]
    rng = np.random.default_rng([20, *dims])
    volume = _hull(dims, room, rng)
    grid = _flat(volume)
    return Scene(name, dims, SHAPES, grid, grid != EMPTY, [_salvo(volume, rng) for _ in range(salvos)])
