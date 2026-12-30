"""Binary protocol for freshly built trusted bundles. No shell or Python in the child."""
import ctypes
import json
from subprocess import run

from runtime.host import Buffer
from reference.scalar import shapes
from .partition import Unsupported


def has_driver():
    try:
        ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return False


class Bundle:
    def __init__(self, source, dest):
        self.source, self.dest = source, dest
        self.graph = source.program.graph
        self.types = shapes(self.graph)
        self.decision = json.loads((dest/"decision.json").read_text())

    def __call__(self,*args):
        values, _ = self.invoke([args])
        return values[0]

    def invoke(self, requests, *, disable_device=False, stop=False):
        if len(requests) not in (1,2):
            raise ValueError("one request or a pair with identical W,b")
        batches = []
        for args in requests:
            inputs = self.source.flatten(*args)
            # Buffer(shape, None) requests output space. It is never an input.
            if len(inputs)!=3 or any(x is None for x in inputs):
                raise ValueError("missing or unexpected input")
            batches.append([bytes(Buffer(s,x).data)
                            for s,x in zip(self.graph["inputs"],inputs)])
        x,w,b = batches[0]
        if batches[-1][1:] != [w,b]:
            raise ValueError("cannot share different snapshots")
        data = w+b+b"".join(row[0] for row in batches)
        route = self.decision["selected"]
        automatic = self.decision["requested"] == "auto"
        log = f"selected {route}\n"

        def execute(name):
            nonlocal log
            binary = self.dest/("host" if name=="cpu" else "device")
            p = run([binary,name,str(len(requests)),"stop" if stop else "run"],
                    input=data,capture_output=True)
            log += p.stderr.decode(errors="replace")
            if p.returncode==3 and name!="cpu":
                return None   # only the capability check may return this
            if p.returncode:
                raise RuntimeError(log+f"child exited {p.returncode}")
            return p.stdout

        if route!="cpu" and (disable_device or not has_driver()):
            output = None
        else:
            output = execute(route)
        if output is None:
            if not automatic:
                raise Unsupported(f"{route} needs a visible CUDA device (sm_80+)")
            log += "unavailable before submission -> cpu\n"
            output = execute("cpu")

        pos, results = 0,[]
        for _ in requests:
            values = []
            for slot in self.graph["returns"]:
                buf = Buffer(self.types[slot])
                size = ctypes.sizeof(buf.data)
                if pos+size > len(output):
                    raise ValueError("short reply")
                ctypes.memmove(buf.data,output[pos:pos+size],size)
                values.append(buf.read())
                pos += size
            if self.source.adapter is not None:
                values = self.source.adapter.restore(values)
            results.append(self.source.program.result.wrap(values))
        if pos != len(output):
            raise ValueError("trailing data")
        return results, log
