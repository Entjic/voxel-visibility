"""Reference point: sweep fresh random families through the whole box on every tick."""
import ctypes as ct

import numpy as np

from native import compiled

P, I, L = ct.c_void_p, ct.c_int, ct.c_long
LIB = compiled("algos/resolve.c")
LIB.resolve_create.restype, LIB.resolve_create.argtypes = P, [P, I, P, P, P, ct.c_uint64]
LIB.resolve_solve.restype, LIB.resolve_solve.argtypes = L, [P, L, P]
LIB.resolve_change.argtypes = [P, L, P, P]
LIB.resolve_counters.argtypes = [P, P]
LIB.resolve_destroy.argtypes = [P]


class Algo:
    at_init, per_tick = 40000, 2000

    def __init__(self, dims, shapes, shape_id, seed=0):
        first = np.cumsum([0] + [len(s) for s in shapes]).astype(np.int32)
        boxes = np.array([b for s in shapes for b in s], np.float64).reshape(-1, 6)
        size, ids = np.array(dims, np.int32), np.ascontiguousarray(shape_id, np.uint8)
        self.n = len(ids)
        self.state = LIB.resolve_create(size.ctypes.data, len(shapes), first.ctypes.data, boxes.ctypes.data, ids.ctypes.data, seed)
        if not self.state:
            raise ValueError("two of the three sides must fit in 64 bits")

    def _solve(self, families):
        out = ct.POINTER(ct.c_int64)()
        count = LIB.resolve_solve(self.state, families, ct.byref(out))
        return np.ctypeslib.as_array(out, (self.n,))[:count].copy()

    def init(self):
        seen = np.zeros(self.n, bool)
        seen[self._solve(self.at_init)] = True
        return seen

    def step(self, cells, new_shapes):
        LIB.resolve_change(self.state, len(cells), cells.ctypes.data, new_shapes.ctypes.data)
        return self._solve(self.per_tick)

    def memory(self):
        out = np.zeros(3, np.int64)
        LIB.resolve_counters(self.state, out.ctypes.data)
        return int(out[2])

    def __del__(self):
        if getattr(self, "state", None):
            LIB.resolve_destroy(self.state)
