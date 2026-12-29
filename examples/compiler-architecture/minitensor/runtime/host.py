"""Synchronous host for Linux x86-64. Only a shared library is needed at runtime."""
import ctypes as C
import json
from math import prod
from pathlib import Path


class Tensor(C.Structure):
    _fields_ = [("data", C.c_void_p), ("bytes", C.c_uint64),
                ("device", C.c_int32), ("dtype", C.c_int32), ("rank", C.c_int64),
                ("size", C.c_int64 * 2), ("stride", C.c_int64 * 2)]


class Buffer:
    def __init__(self, shape, value=None):
        self.shape = shape
        self.data = (C.c_float * prod(shape))()
        if value is None:
            C.memset(self.data, 0xff, C.sizeof(self.data))
        elif not shape:
            if type(value) not in (int, float):
                raise ValueError("expected a scalar")
            self.data[0] = value
        elif len(shape) == 1:
            self.data[:] = self.vector(value, shape[0])
        else:
            m, n = shape
            if not isinstance(value, list) or len(value) != m:
                raise ValueError(f"expected {m} rows")
            for i, row in enumerate(value):
                self.data[i*n:(i+1)*n] = self.vector(row, n)

    @staticmethod
    def vector(row, width):
        if (not isinstance(row, list) or len(row) != width or
                any(type(x) not in (int, float) for x in row)):
            raise ValueError(f"expected {width} numbers")
        return row

    def descriptor(self):
        stride = (self.shape[1], 1) if len(self.shape) == 2 else (1,) * len(self.shape)
        return Tensor(C.addressof(self.data), C.sizeof(self.data), 1, 1, len(self.shape),
                      tuple(self.shape), stride)

    def read(self):
        if not self.shape:
            return self.data[0]
        if len(self.shape) == 1:
            return self.data[:]
        m, n = self.shape
        return [self.data[i*n:(i+1)*n] for i in range(m)]


def descriptors(buffers):
    return (Tensor * len(buffers))(*(b.descriptor() for b in buffers))


class Model:
    def __init__(self, path):
        self.lib = C.CDLL(str(Path(path).resolve()))
        self.lib.mt_graph_v1.argtypes = []
        self.lib.mt_graph_v1.restype = C.c_char_p
        self.graph = json.loads(self.lib.mt_graph_v1())
        if self.graph["abi"] != 1 or self.graph["mode"] != "ordered_f32":
            raise ValueError("unsupported library")
        self.run = self.lib.mt_run_v1
        self.run.argtypes = [C.POINTER(Tensor), C.c_size_t] * 2
        self.run.restype = C.c_int
        self.inputs = self.graph["inputs"]
        shapes = self.inputs + [op["shape"] for op in self.graph["steps"]]
        self.outputs = [shapes[i] for i in self.graph["returns"]]

    def bind(self, values):
        if len(values) != len(self.inputs) or any(x is None for x in values):
            raise ValueError("missing or unexpected input")
        return [Buffer(s, x) for s, x in zip(self.inputs, values)]

    def invoke(self, inputs, *, prefill=None):
        outputs = [Buffer(s) for s in self.outputs]
        if prefill is not None:
            for out in outputs:
                out.data[:] = [prefill] * len(out.data)
        status = self.run(descriptors(inputs), len(inputs), descriptors(outputs), len(outputs))
        if status:
            raise RuntimeError(f"mt_run_v1 failed with status {status} (see runtime/mt.h)")
        return outputs
