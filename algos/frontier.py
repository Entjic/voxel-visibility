"""Backward search from the visible frontier; all candidate cells share one prefix tree of sampled lines."""
import ctypes as ct

import numpy as np

from native import compiled

P, I, L = ct.c_void_p, ct.c_int, ct.c_long
LIB = compiled("algos/frontier.c", "-ffp-contract=off")
LIB.frontier_create.restype = P
LIB.frontier_create.argtypes = [I, I, I, P, I, P, P, I, P, ct.c_uint64, I]
LIB.frontier_init.restype = LIB.frontier_step.restype = LIB.frontier_flush.restype = L
LIB.frontier_init.argtypes = LIB.frontier_flush.argtypes = [P, I, P]
LIB.frontier_step.argtypes = [P, L, P, P, I, P]
LIB.frontier_counters.argtypes = [P, P]
LIB.frontier_witness.argtypes = [P, L, P]
LIB.frontier_destroy.argtypes = [P]


class Algo:
    families = 250, 7500
    climb = 32

    def __init__(self, dims, shapes, shape_id, seed=0):
        first = np.cumsum([0] + [len(s) for s in shapes]).astype(np.int32)
        boxes = np.array([b for s in shapes for b in s], np.float32).reshape(-1, 6)
        ids, families = np.ascontiguousarray(shape_id, np.uint8), np.array(self.families, np.int32)
        self.n, self.out = len(ids), np.empty(len(ids), np.int32)
        self.state = LIB.frontier_create(*dims, ids.ctypes.data, len(shapes), first.ctypes.data, boxes.ctypes.data,
                                         len(families), families.ctypes.data, seed + 1, self.climb)

    def _cells(self, count):
        return self.out[:count].astype(np.int64)

    def init(self):
        seen = np.zeros(self.n, bool)
        seen[self._cells(LIB.frontier_init(self.state, len(self.families), self.out.ctypes.data))] = True
        return seen

    def step(self, cells, new_shapes):
        return self._cells(LIB.frontier_step(self.state, len(cells), cells.ctypes.data, new_shapes.ctypes.data, 1,
                                             self.out.ctypes.data))

    def flush(self):
        return self._cells(LIB.frontier_flush(self.state, len(self.families), self.out.ctypes.data))

    def witness(self, cell):
        line = np.zeros(6)
        return line if LIB.frontier_witness(self.state, cell, line.ctypes.data) else None

    def memory(self):
        out = np.zeros(15, np.int64)
        LIB.frontier_counters(self.state, out.ctypes.data)
        return int(out[12])

    def __del__(self):
        if getattr(self, "state", None):
            LIB.frontier_destroy(self.state)
