"""Run once per process with isolated compiler caches. No shape interception."""

import sys
from factorial import ids, fine, coarse
from runner import make, add, close, save, torch, perf_counter_ns, compilation_counter


def main(grid):
    e, d = make(True, grid)
    try:
        d["steps"] = []
        for i in range(5):
            e.reset_prefix_cache()
            add(e, str(i), ids(60, 1), 1)
            torch.cuda.synchronize()
            t = perf_counter_ns()
            answer = e.step()
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - t) / 1e6
            assert answer[0].num_cached_tokens == 0
            d["steps"].append(
                dict(
                    ms=elapsed,
                    tokens=list(answer[0].outputs[0].token_ids),
                    alloc=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                )
            )
        d["after"] = vars(compilation_counter).copy()
        save("startup", d)
    finally:
        close(e)


if __name__ == "__main__":
    main({"fine": fine, "coarse": coarse}[sys.argv[1]])
