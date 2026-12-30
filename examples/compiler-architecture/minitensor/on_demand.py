"""Development host. Compare the same requests with and without a compiler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock

import mt
from reference.scalar import compare
from schedules import layer
from test_service import ask


def source(m):
    return mt.trace(layer, [mt.TensorSpec(s) for s in [(m,3), (3,2), (2,)]])


def data(m, g):
    return [[[i+1.,0.,0.] for i in range(m)],
            [[2. if g == 7 else 4.,-1.], [3.,2.], [-1.,4.]],
            [1. if g == 7 else 10.,-1.]]


class Specialize:
    """One fixed graph family, pipeline, target and ABI per cache instance."""
    def __init__(self, pool, builder, budget):
        self.pool = pool
        self.builder = builder
        self.budget = budget
        self.lock = Lock()
        self.jobs = {}

    def select(self, m):
        if type(m) is not int or not 2 <= m <= 8:
            raise ValueError("outside service")
        with self.lock:
            if m not in self.jobs:
                if not self.budget:
                    return "budget", None
                self.jobs[m] = self.pool.submit(self.builder, m)
                self.budget -= 1
                return "start", None
            job = self.jobs[m]
            if not job.done():
                return "pending", None
            if job.exception() is not None:
                return "failed", None
            return "exact", job.result()


def replay(package, tool, directory):
    # Hold a validated but unpublished candidate until a second request has
    # gone through. This is a deterministic interleaving, not a latency test.
    release = Event()

    def build(m):
        fn = mt.compile(source(m), tool=tool, opt="auto", output=directory/str(m))
        args = data(m,7)
        compare(fn.source.program.graph, [fn(*args)], [fn.source.reference(*args)])
        if not release.wait(timeout=60):
            raise TimeoutError("publication stalled")
        return fn

    with ThreadPoolExecutor(max_workers=1) as pool:
        cache = Specialize(pool, build, 1 if tool else 0)
        history = [(5,7), (5,8), (5,8), (7,8), (4,8), (5,8)]
        for i, (m,g) in enumerate(history):
            if i == 2 and tool:
                release.set()
                cache.jobs[5].result()
            why, fn = cache.select(m)
            args = data(m,g)
            if fn is None:
                tag, out = ask(package/"service", "linear", "direct", args)
                tag = tag.split()[0]
            else:
                out, tag = [fn(*args)], "whole5"
            ref = source(m)
            compare(ref.program.graph, out, [ref.reference(*args)])
            print(m, g, why, tag, out[0][0][0])
        if tool:
            assert why == "exact" and cache.select(7)[0] == "budget"
        assert len(cache.jobs) == int(bool(tool))
        print("builds", len(cache.jobs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--tool", type=Path, help="omit to run only AOT")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        replay(args.root, args.tool, Path(tmp))
