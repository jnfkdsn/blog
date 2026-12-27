"""Offline audit of the packaged measurements. No GPU or third party packages."""

import json
import math
import sys
from pathlib import Path
from statistics import median

FOLDER = Path(__file__).with_name("results")


def read(name):
    return json.loads((FOLDER / (name + ".json")).read_text())


def counters():
    data = read("counters")
    d, t, m = 128, 16384, 256
    blocks = d * t // m
    loaders = []
    for name, c in data["counts"].items():
        reps = data["calls"]
        assert c["sm__ctas_launched.sum"] == reps * (2 * blocks + d)
        writes = d * t // 8 + 2 * blocks + blocks // 8
        if name == "save":
            writes += 2 * d * t // 8
        load = c["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
        store = c["l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"]
        assert store == writes * reps
        assert load == (4 * d * t // 8 + 2 * d * 2 * (blocks // d // 8) + (blocks - d) * 4) * reps
        loaders.append(load)
        print(name, "store sectors per call", writes, "instructions", c["smsp__inst_executed.sum"])
    assert loaders[0] == loaders[1]


def show(file):
    for size, v in json.loads(Path(file).read_text()).items():
        if not isinstance(v, dict) or "times" not in v:
            continue
        for name, row in v["times"].items():
            samples = row["samples"]
            assert len(samples) == 15 and all(math.isfinite(t) and t > 0 for t in samples)
            assert median(samples) == row["us"]
            print(Path(file).stem, size, name, median(samples), min(samples), max(samples))


def timings():
    for name in ("scan", "ssd", "cuts", "fla"):
        for suffix in ("", "-again"):
            show(FOLDER / (name + suffix + ".json"))


def boundaries():
    s = read("ssd")
    for n in ("1", "3", "64"):
        lengths = s[n]["lengths"]
        for m, v in s[n]["checks"].items():
            edges = set(range(0, sum(lengths), int(m)))
            pos = 0
            for t in lengths:
                pos += t
                edges.add(pos)
            assert v["modes_equal"]
            assert len(edges) == v["blocks"] + 1 and v["square"] == v["blocks"] * int(m) ** 2
            if n == "3":
                assert sorted(edges) == v["edges"]
                assert [v["edges"][i + 1] for i in v["last"]] == [65, 96, 225]
                assert v["other_sequences_unchanged"]
    assert s["with_empty"][1] == [1, -1, 2]
    for n, lens in [("3", [65, 31, 129]), ("125", [33] * 124 + [4])]:
        for mode, v in read("cuts")[n]["cases"].items():
            pos = 0
            edges = [0]
            for t in lens:
                shift = {"aligned": 0, "offset": 37, "grid": pos}[mode]
                edges.extend(pos + j for j in range(64 - shift % 64, t, 64))
                pos += t
                edges.append(pos)
            assert len(edges) - 1 == v["blocks"]
            if n == "3":
                assert edges == v["bounds"]
            print(n, mode, "chunks", len(edges) - 1)
    pack = read("fla")["packed"]
    assert pack["other_requests_unchanged"] and pack["in_place_exact"]
    assert pack["indices"] == [
        [i, j] for i, t in enumerate([65, 31, 129]) for j in range(math.ceil(t / 64))
    ]
    assert pack["transpose_only"] > 1 and max(pack["vk"]) < 1e-6
    trace = read("trace")
    for name in ("b32", "b64"):
        m = int(name[1:])
        entry = trace["launches"][name][-1]
        nt = math.ceil(129 / m)
        assert entry["grid"][0] % nt == 0
        print(name, "output tiles along V", entry["grid"][0] // nt)
    print("FLA kernels", trace["names"])


def resume():
    d = read("qwen")
    print("cache", d["cache"])
    for n in ("37", "64"):
        for k in ("both", "oldest_zero", "lost_conv", "lost_state"):
            test = d[n][k]
            if k in ("both", "oldest_zero"):
                assert all(not any(x) if isinstance(x, list) else x == 0 for x in test.values())
            else:
                assert test["conv"] == 0 and test["state"] > 0
            print(
                n,
                k,
                "first 4",
                test["first_four"],
                "state",
                test["state"],
                "successor",
                test["next1"],
            )


if __name__ == "__main__":
    if sys.argv[1:]:
        for path in sys.argv[1:]:
            show(path)
        sys.exit(0)
    counters()
    timings()
    show(FOLDER / "ssd-first.json")
    boundaries()
    resume()
