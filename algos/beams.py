"""Conservative flood per direction class, then branch and bound over boxes in line space."""
import ctypes as ct

import numpy as np

from native import compiled

P, I = ct.c_void_p, ct.c_int
LIB = compiled("algos/beams.c", "-ffast-math")
LIB.beams_new.restype = LIB.beams_out.restype = LIB.beams_wit.restype = P
LIB.beams_new.argtypes = [I, I, I, I, P, P, P, ct.c_uint64]
LIB.beams_init.argtypes = LIB.beams_flush.argtypes = [P, I]
LIB.beams_step.argtypes = [P, P, P, I, I, I]
LIB.beams_out.argtypes = LIB.beams_wit.argtypes = LIB.beams_record.argtypes = LIB.beams_free.argtypes = [P]
LIB.beams_memory.restype, LIB.beams_memory.argtypes = ct.c_uint64, [P]


class Algo:
    init_depth, step_depth, flush_depth = 8, 3, 8

    def __init__(self, dims, shapes, shape_id, seed=0):
        first = np.cumsum([0] + [len(s) for s in shapes]).astype(np.int32)
        boxes = np.array([b for s in shapes for b in s], np.float32).reshape(-1, 6)
        ids = np.ascontiguousarray(shape_id, np.uint8)
        self.n = len(ids)
        self.state = LIB.beams_new(*dims, len(shapes), first.ctypes.data, boxes.ctypes.data, ids.ctypes.data, seed + 1)
        LIB.beams_record(self.state)

    def _cells(self, count):
        out = ct.cast(LIB.beams_out(self.state), ct.POINTER(ct.c_int32))
        return np.ctypeslib.as_array(out, (self.n,))[:count].astype(np.int64)

    def init(self):
        seen = np.zeros(self.n, bool)
        seen[self._cells(LIB.beams_init(self.state, self.init_depth))] = True
        return seen

    def step(self, cells, new_shapes):
        return self._cells(LIB.beams_step(self.state, cells.ctypes.data, new_shapes.ctypes.data, len(cells), self.step_depth, 0))

    def flush(self):
        return self._cells(LIB.beams_flush(self.state, self.flush_depth))

    def witness(self, cell):
        lines = ct.cast(LIB.beams_wit(self.state), ct.POINTER(ct.c_double))
        line = np.ctypeslib.as_array(lines, (self.n, 6))[cell]
        return line if line[3:].any() else None

    def memory(self):
        return int(LIB.beams_memory(self.state))

    def __del__(self):
        if getattr(self, "state", None):
            LIB.beams_free(self.state)
