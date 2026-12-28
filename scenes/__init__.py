"""Benchmark cases `object/workload`. Cell (x, y, z) has index x + X * (z + Z * y)."""
import zlib
from dataclasses import dataclass
from fnmatch import fnmatch
from functools import partial

import numpy as np

from . import objects, workloads
from .objects import BUILT, CUBE, EMPTY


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

    @property
    def changes(self):
        return sum(len(cells) for salvo in self.salvos for cells, _ in salvo)


SMALL, MEDIUM, LARGE = (23, 23, 23), (45, 33, 35), (67, 41, 47)
PLAYER_BUILT = sorted(path.stem for path in BUILT.glob("*.npz"))
GENERATED = {name: partial(getattr(objects, name), dims=MEDIUM)
             for name in ("solid", "shell", "foam", "rubble", "louvres", "shafts", "maze")}
HULLS = {"hull-small": partial(objects.hull, dims=SMALL, room=7), "hull-medium": partial(objects.hull, dims=MEDIUM, room=7),
         "hull-large": partial(objects.hull, dims=LARGE)}
SIZES = {f"hull-{n}k": partial(objects.hull, dims=dims) for n, dims in
         ((4, (16, 16, 16)), (16, (32, 16, 32)), (66, (64, 32, 32)), (131, (64, 32, 64)), (262, (64, 64, 64)), (524, (128, 64, 64)))}
OBJECTS = {**{name: lambda rng, name=name: objects.built(name) for name in PLAYER_BUILT}, **HULLS, **GENERATED, **SIZES}

SUITES = {
    "built": [f"{o}/{w}" for o in PLAYER_BUILT for w in ("salvo", "burst", "breach", "drill", "decay", "doors", "repair")],
    "generated": [f"{o}/{w}" for o in (*HULLS, *GENERATED) for w in ("salvo", "breach", "repair")],
    "scaling": [f"{o}/salvo" for o in SIZES],
    "quick": ["hull-small/salvo", "vine-ridden-golem/salvo", "hull-small/repair", "shafts/breach"],
}


def names(suite="full", pattern="*"):
    cases = SUITES[suite] if suite != "full" else SUITES["built"] + SUITES["generated"] + SUITES["scaling"]
    return [case for case in cases if fnmatch(case, pattern)]


def flat(volume):
    return np.ascontiguousarray(volume.transpose(1, 2, 0)).ravel()


def assemble(name, shapes, volume, salvos, scored=None):
    """salvos: lists of ticks {(x, y, z): new shape}."""
    dims = volume.shape
    index = lambda c: c[0] + dims[0] * (c[2] + dims[2] * c[1])
    batches = [[(np.array([index(c) for c in tick], np.int64), np.array(list(tick.values()), np.uint8)) for tick in salvo]
               for salvo in salvos]
    grid = flat(volume.astype(np.uint8))
    return Scene(name, tuple(map(int, dims)), shapes, grid, grid != EMPTY if scored is None else scored, batches)


def load(name, instance=0):
    """Another instance is a fresh draw of the same case: a different generated object, hit in different places."""
    kind, workload = name.split("/")
    rng = np.random.default_rng([zlib.crc32(name.encode()), instance])
    shapes, volume = OBJECTS[kind](np.random.default_rng([zlib.crc32(kind.encode()), instance]))
    volume = volume.astype(np.uint8)
    before = volume.copy()
    return assemble(name, shapes, before, getattr(workloads, workload)(volume, rng))
