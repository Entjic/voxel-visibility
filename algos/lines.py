"""Persistent lines: every line waits at the cell that stops it and walks on when that cell goes."""
import ctypes as ct

import numpy as np

from native import compiled

P, I = ct.c_void_p, ct.c_int
LIB = compiled("algos/lines.c")
LIB.lines_new.restype = P
LIB.lines_new.argtypes = [P, I, P, P, P, I, P, I]
LIB.lines_cfg.argtypes = [P, I, I]
LIB.lines_init.argtypes = LIB.lines_flush.argtypes = LIB.lines_stats.argtypes = [P, P]
LIB.lines_step.argtypes = [P, I, P, P, P]
LIB.lines_free.argtypes = [P]
STRIDE = np.array([0.8566748838545029, 0.733891856627126, 0.6287067210378087, 0.5385972572236101])


class Algo:
    families = 16384
    reservoir = 1024
    immediate = 32
    probes = 32

    def __init__(self, dims, shapes, shape_id, seed=0):
        if sorted(dims)[1] > 64:
            raise ValueError("two of the three sides must fit in 64 bits")
        first = np.cumsum([0] + [len(s) for s in shapes]).astype(np.int32)
        boxes = np.array([b for s in shapes for b in s], np.float64).reshape(-1, 6)
        size, ids = np.array(dims, np.int32), np.ascontiguousarray(shape_id, np.uint8)
        i = np.arange(self.families)
        sample = (np.random.default_rng(seed).random(4) + (i + 1)[:, None] * STRIDE) % 1
        family = np.column_stack([sample, (i % 6 + .5) / 6])
        self.n, self.out = len(ids), np.zeros(len(ids) + 16, np.int64)
        self.state = LIB.lines_new(size.ctypes.data, len(shapes), first.ctypes.data, boxes.ctypes.data, ids.ctypes.data,
                                   self.families, family.ctypes.data, self.reservoir)
        LIB.lines_cfg(self.state, self.immediate, self.probes)

    def init(self):
        seen = np.zeros(self.n, np.uint8)
        LIB.lines_init(self.state, seen.ctypes.data)
        return seen.astype(bool)

    def step(self, cells, new_shapes):
        return self.out[:LIB.lines_step(self.state, len(cells), cells.ctypes.data, new_shapes.ctypes.data,
                                        self.out.ctypes.data)].copy()

    def flush(self):
        return self.out[:LIB.lines_flush(self.state, self.out.ctypes.data)].copy()

    def memory(self):
        out = np.zeros(16, np.int64)
        LIB.lines_stats(self.state, out.ctypes.data)
        return int(out[10])

    def __del__(self):
        if getattr(self, "state", None):
            LIB.lines_free(self.state)
