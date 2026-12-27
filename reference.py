"""Ground truth: a scalar ray caster (reference.c), a targeted search per cell, and a proof of invisibility."""
import ctypes
import hashlib
import os

import numpy as np

from native import ROOT, compiled

CACHE = ROOT / "build" / "reference"
SEED = 0x5EED0FACADE
FAMILIES = 60000
SEARCH_BUDGET = 200000


def _library():
    lib = compiled("reference.c")
    array = lambda t: np.ctypeslib.ndpointer(t, flags="C")
    scene = [array(np.int32), array(np.uint8), array(np.int32), array(np.float64)]
    u64, long, dbl, i32 = ctypes.c_uint64, ctypes.c_long, ctypes.c_double, ctypes.c_int
    lib.expose.argtypes = scene + [u64, long, long, array(np.uint32)]
    lib.one_family.argtypes = scene + [i32, i32, dbl, dbl, dbl, dbl, array(np.uint32)]
    lib.line_reaches.argtypes = scene + [long, array(np.float64)]
    lib.search.argtypes = scene + [long, u64, long, array(np.float64)]
    lib.expose.restype = lib.search.restype = long
    lib.one_family.restype = None
    return lib


LIB = _library()


def pack(dims, shapes, grid):
    first = np.cumsum([0] + [len(s) for s in shapes]).astype(np.int32)
    boxes = np.array([b for s in shapes for b in s], np.float64).reshape(-1, 6)
    return np.array(dims, np.int32), np.ascontiguousarray(grid, np.uint8), first, boxes


def expose(dims, shapes, grid, families, first=0, seed=SEED):
    hits = np.zeros(len(grid), np.uint32)
    LIB.expose(*pack(dims, shapes, grid), seed, first, families, hits)
    return hits


def one_family(dims, shapes, grid, axis, sign, su, sv, ou, ov):
    hits = np.zeros(len(grid), np.uint32)
    LIB.one_family(*pack(dims, shapes, grid), axis, sign, su, sv, ou, ov, hits)
    return hits.astype(bool)


def fingerprint(dims, shapes, grid):
    h = hashlib.sha1(repr((tuple(dims), shapes)).encode())
    h.update(np.ascontiguousarray(grid, np.uint8).tobytes())
    return h.hexdigest()[:20]


def exposure(dims, shapes, grid, families=FAMILIES, cache=True):
    """How many of the random families reach each cell."""
    path = CACHE / f"{fingerprint(dims, shapes, grid)}-{families}.npy"
    if cache and path.exists():
        return np.load(path)
    hits = expose(dims, shapes, grid, families)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.npy")
        np.save(partial, hits)
        os.replace(partial, path)
    return hits


def search(dims, shapes, grid, cells, budget=SEARCH_BUDGET, seed=SEED):
    """bool per cell: a free line was found and re-cast from outside. False means unresolved, not invisible."""
    packed = pack(dims, shapes, grid)
    found = np.zeros(len(cells), bool)
    for i, cell in enumerate(map(int, cells)):
        witness = np.zeros(6)
        found[i] = LIB.search(*packed, cell, seed, budget, witness) < 0 and LIB.line_reaches(*packed, cell, witness)
    return found


def certifies(dims, shapes, grid, cell, witness):
    """witness = (x, y, z, dx, dy, dz): a point on the line and a direction from the cell outwards, in box coordinates."""
    if witness is None:
        return False
    line = np.array(witness, np.float64)
    return line.shape == (6,) and bool(LIB.line_reaches(*pack(dims, shapes, grid), cell, line))


def _covers_face(boxes, axis, side):
    touching = [b for b in boxes if (b[axis + 3] >= 1 if side else b[axis] <= 0)]
    u, v = [i for i in range(3) if i != axis]
    cuts = lambda i: sorted({0.0, 1.0, *(min(max(b[j], 0.0), 1.0) for b in touching for j in (i, i + 3))})
    us, vs = cuts(u), cuts(v)
    return all(any(b[u] <= u0 and b[u + 3] >= u1 and b[v] <= v0 and b[v + 3] >= v1 for b in touching)
               for u0, u1 in zip(us, us[1:]) for v0, v1 in zip(vs, vs[1:]))


def sealed(dims, shapes, grid):
    """Proof of invisibility: no face-connected way from outside through faces not fully covered by a shape."""
    X, Y, Z = dims
    g = np.asarray(grid).reshape(Y, Z, X)
    array_axis = {0: 2, 1: 0, 2: 1}
    covered = np.array([[[_covers_face(s, a, side) for side in (0, 1)] for a in range(3)] for s in shapes])
    full = np.zeros(len(shapes), bool)
    full[1] = True
    shut = np.pad(covered[g], [(1, 1)] * 3 + [(0, 0)] * 2)
    solid = np.pad(full[g], 1)
    reached = np.ones(solid.shape, bool)
    reached[1:-1, 1:-1, 1:-1] = False
    entered = reached.copy()
    while True:
        before = entered.sum(), reached.sum()
        for a in range(3):
            for side in (0, 1):
                ax = array_axis[a]
                way = np.roll(reached & ~shut[..., a, side], 1 if side else -1, ax)
                entered |= way
                reached |= way & ~solid & ~shut[..., a, 1 - side]
        if (entered.sum(), reached.sum()) == before:
            return ~entered[1:-1, 1:-1, 1:-1].ravel()
