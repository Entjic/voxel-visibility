"""Bit-parallel sweep of whole families, limited to the lines that can touch the changed cells."""
import ctypes as ct

import numpy as np

from native import compiled

P, I, L, D = ct.c_void_p, ct.c_int, ct.c_long, ct.c_double
LIB = compiled("algos/sweep.c")
LIB.sweep_new.restype = P
LIB.sweep_new.argtypes = [P, I, P, P, P]
LIB.sweep_add_family.argtypes = [P, I, I, D, D, D, D]
LIB.sweep_change.argtypes = [P, P, P, L]
LIB.sweep_run.restype, LIB.sweep_run.argtypes = L, [P, P, L, L, L]
LIB.sweep_out.restype, LIB.sweep_out.argtypes = ct.POINTER(ct.c_int32), [P]
LIB.sweep_truncate.argtypes = [P, L]
LIB.sweep_stats.argtypes = [P, P]
LIB.sweep_free.argtypes = [P]
STRIDE = np.array([0.8566748838545029, 0.733891856627126, 0.6287067210378087, 0.5385972572236101])
CHUNK = 8192


class Algo:
    per_tick, per_flush, extra_at_init = 256, 7936, 24576
    longest_wait = 11

    def __init__(self, dims, shapes, shape_id, seed=0):
        first = np.cumsum([0] + [len(s) for s in shapes]).astype(np.int32)
        boxes = np.array([b for s in shapes for b in s], np.float64).reshape(-1, 6)
        size, ids = np.array(dims, np.int32), np.ascontiguousarray(shape_id, np.uint8)
        self.n = len(ids)
        self.state = LIB.sweep_new(size.ctypes.data, len(shapes), first.ctypes.data, boxes.ctypes.data, ids.ctypes.data)
        self.shift, self.total = np.random.default_rng(seed).random(4), 0
        for count in [self.per_tick, self.per_flush] + [CHUNK] * (self.extra_at_init // CHUNK):
            self._add(count)
        self.pending, self.waited = [], 0

    def _add(self, count):
        i = np.arange(self.total + 1, self.total + count + 1)
        x = (self.shift + STRIDE * i[:, None]) % 1
        axis, sign, a, b = i % 6 // 2, i % 2 * 2 - 1, 2 * x[:, 0] - 1, 2 * x[:, 1] - 1
        similar_together = np.lexsort(((8 * b + 8).astype(int), (8 * a + 8).astype(int), sign, axis))
        for k in similar_together:
            if LIB.sweep_add_family(self.state, int(axis[k]), int(sign[k]), a[k], b[k], x[k, 2], x[k, 3]):
                raise RuntimeError("too many distinct shape masks")
        self.total += count

    def _run(self, cells, start, stop):
        where, count = (None, -1) if cells is None else (cells.ctypes.data, len(cells))
        found = LIB.sweep_run(self.state, where, count, start, stop)
        return np.ctypeslib.as_array(LIB.sweep_out(self.state), (self.n,))[:found].astype(np.int64)

    def init(self):
        seen = np.zeros(self.n, bool)
        seen[self._run(None, 0, self.total)] = True
        LIB.sweep_truncate(self.state, self.per_tick + self.per_flush)
        return seen

    def step(self, cells, new_shapes):
        found = np.zeros(0, np.int64)
        if len(cells):
            LIB.sweep_change(self.state, cells.ctypes.data, new_shapes.ctypes.data, len(cells))
            self.pending.append(cells)
            found = self._run(cells, 0, self.per_tick)
        self.waited += bool(self.pending)
        return np.concatenate([found, self.flush()]) if self.waited >= self.longest_wait else found

    def flush(self):
        if not self.pending:
            return np.zeros(0, np.int64)
        cells = np.concatenate(self.pending)
        self.pending, self.waited = [], 0
        return self._run(cells, self.per_tick, self.per_tick + self.per_flush)

    def memory(self):
        out = np.zeros(6, np.int64)
        LIB.sweep_stats(self.state, out.ctypes.data)
        return int(out[5])

    def __del__(self):
        if getattr(self, "state", None):
            LIB.sweep_free(self.state)
