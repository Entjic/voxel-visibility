"""What happens to it. A workload mutates the volume and returns salvos: lists of ticks {cell: new shape}."""
import numpy as np

from .objects import EMPTY

IDLE = {}


def _clear(volume, cells, tick):
    for cell in map(tuple, cells):
        if volume[cell] != EMPTY:
            volume[cell] = tick[cell] = EMPTY


def _place(volume, blocks, tick):
    for cell, shape in blocks:
        volume[cell] = tick[cell] = shape


def _ball(volume, centre, reach, rng):
    lo, hi = np.maximum(centre - int(reach + 2), 0), np.minimum(centre + int(reach + 3), volume.shape)
    cells = np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
    return cells[np.linalg.norm(cells - centre, axis=1) < reach * rng.uniform(.8, 1.1, len(cells))]


def _impact(volume, at, axis, side):
    """First occupied cell along a shot, or None."""
    at = np.array(at)
    line = [slice(c, c + 1) for c in at]
    line[axis] = slice(None)
    hit = np.flatnonzero(volume[tuple(line)])
    if not len(hit):
        return None
    at[axis] = hit[-1] if side else hit[0]
    return at


def _blasts(volume, rng, aim, axis, side, count):
    tick, dims = {}, np.array(volume.shape)
    for _ in range(count):
        at = _impact(volume, np.clip(np.rint(rng.normal(aim, dims.min() / 9)), 0, dims - 1).astype(int), axis, side)
        if at is not None:
            _clear(volume, _ball(volume, at, rng.uniform(1.5, 2.8), rng), tick)
    return tick


def _target(volume, rng):
    return rng.uniform(.25, .75, 3) * volume.shape, rng.choice([0, 2]), rng.integers(2)


def salvo(volume, rng, salvos=6):
    """Twelve explosions per tick for eight ticks, all around one point of the surface; six salvos."""
    out = []
    for _ in range(salvos):
        target = _target(volume, rng)
        out.append([_blasts(volume, rng, *target, 12) for _ in range(8)] + [IDLE] * 2)
    return out


def burst(volume, rng):
    """A single explosion that takes out a large part at once."""
    aim, axis, side = _target(volume, rng)
    at, tick = _impact(volume, aim.astype(int), axis, side), {}
    _clear(volume, _ball(volume, at, min(volume.shape) / 2.5, rng), tick)
    return [[tick] + [IDLE] * 9]


def breach(volume, rng, holes=12):
    """One cell at a time, far apart: each hole is as small as it can be."""
    out = []
    for _ in range(holes):
        aim, axis, side = _target(volume, rng)
        at, tick = _impact(volume, aim.astype(int), axis, side), {}
        if at is not None:
            _clear(volume, [at], tick)
        out.append([tick] + [IDLE] * 4)
    return out


def drill(volume, rng, tunnels=4, length=20):
    """Tunnels that advance by one cell per tick."""
    out = []
    for _ in range(tunnels):
        aim, axis, side = _target(volume, rng)
        ticks = []
        for _ in range(length):
            at, tick = _impact(volume, aim.astype(int), axis, side), {}
            if at is not None:
                _clear(volume, [at], tick)
            ticks.append(tick)
        out.append(ticks)
    return out


def decay(volume, rng, salvos=4, ticks=10, per_tick=40):
    """Random cells vanish, most of them deep inside where nothing becomes visible."""
    out = []
    for _ in range(salvos):
        out.append([])
        for _ in range(ticks):
            solid, tick = np.argwhere(volume), {}
            _clear(volume, solid[rng.choice(len(solid), min(per_tick, len(solid)), replace=False)], tick)
            out[-1].append(tick)
    return out


def doors(volume, rng, count=4, rounds=3):
    """Openings of 3x3 cells, three deep, that open and close again within a few ticks."""
    gates = []
    while len(gates) < count:
        aim, axis, side = _target(volume, rng)
        at = _impact(volume, aim.astype(int), axis, side)
        if at is None:
            continue
        reach = [slice(max(c - 1, 0), c + 2) for c in at]
        reach[axis] = slice(max(at[axis] - 2, 0), at[axis] + 1) if side else slice(at[axis], at[axis] + 3)
        cells = np.stack(np.meshgrid(*(np.arange(volume.shape[i])[s] for i, s in enumerate(reach)), indexing="ij"), -1)
        gates.append([(tuple(c), volume[tuple(c)]) for c in cells.reshape(-1, 3) if volume[tuple(c)] != EMPTY])
    out = []
    for r in range(rounds):
        first, second = {}, {}
        _clear(volume, [c for c, _ in gates[r % count]], first)
        _place(volume, gates[r % count], second)
        _clear(volume, [c for c, _ in gates[(r + 1) % count]], second)
        third = {}
        _place(volume, gates[(r + 1) % count], third)
        out.append([first, IDLE, second, IDLE, third, IDLE])
    return out


def repair(volume, rng, rounds=3):
    """Explosions, after which most of the destroyed cells are put back."""
    out = []
    for _ in range(rounds):
        before, target = volume.copy(), _target(volume, rng)
        ticks = [_blasts(volume, rng, *target, 12) for _ in range(2)]
        lost = [c for tick in ticks for c in tick]
        lost = [lost[i] for i in rng.permutation(len(lost))[:int(.7 * len(lost))]]
        for part in (lost[::2], lost[1::2]):
            tick = {}
            _place(volume, [(c, before[c]) for c in part], tick)
            ticks.append(tick)
        out.append(ticks + [IDLE])
    return out
