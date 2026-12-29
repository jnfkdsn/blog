"""Optional reduction of local .bf16 and profiler records. No GPU or pickle reader."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np

from studies import CASES

TAGS = ("cold warm small exact wide on heads cross-on cross-heads cut overload "
        "copy foreign strict64 strict128 bad").split()
V = 151936


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(path, shape):
    # Place little-endian BF16 in the high 16 bits of an IEEE float32.
    x = (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4")
    assert np.isfinite(x).all()
    return x.reshape(shape)


def scores(a, b):
    def p(x):
        y = x.astype(np.float64)
        w = np.exp(y - y.max())
        return w / w.sum()

    return dict(changed=int(np.count_nonzero(b-a)), linf=float(abs(b-a).max()),
                tv=round(float(abs(p(b)-p(a)).sum()) / 2, 9),
                top=[int(a.argmax()), int(b.argmax())],
                joint_max=[np.flatnonzero(x == x.max()).tolist() for x in (a, b)])


def numeric(root, tags=TAGS[:-1]):
    def z(tag, key):
        return convert(root / tag / (key + ".bf16"), (-1, V))

    def page(tag, name):
        return convert(root / tag / (name + ".bf16"), (28, 8, 16, 256))

    result = {}
    base = tags[0]
    for tag in tags:
        run = read(root / tag / "run.json")
        assert run["mode"] == tag
        recorded = {s["name"]: s for s in run["steps"]}
        hist, after = page(tag, "history"), page(tag, "after")
        target = {"cross-on": "heads", "cross-heads": "on"}.get(tag, tag)
        ref = page(target, "saved" if tag in ("copy", "foreign") else "history")
        assert after.tobytes() == ref.tobytes()
        delta = np.abs(page(base, "history") - hist)
        r = result[tag] = dict(
            page_hash=[digest(root/tag/f"{s}.bf16") for s in ("history", "after")],
            B=z(tag, "pair0")[1, [12095, 26081]].tolist(),
            kv_changes=[[(int(np.count_nonzero(u)), float(u.max())) for u in
                         np.split(layer, 2, axis=-1)] for layer in delta])
        for key in ("pair0", "pair1", "one0", "one1", "next0"):
            values = z(tag, key)
            assert list(values.shape) == recorded[key]["shape"], (tag, key)
            assert values.argmax(axis=1).tolist() == recorded[key]["top"], (tag, key)
            r[key] = [scores(a, b) for a, b in zip(z(base, key), values, strict=True)]
        nxt, = z(tag, "next0")
        # Keep both the original runner-up and the new challenger visible.
        r["next_scores"] = {str(k): float(nxt[k]) for k in (11, 220, 323)}
        best = np.argsort(-nxt, kind="stable")[:2]
        r["next_top2"] = [[int(k), float(nxt[k])] for k in best]
        r["within"] = scores(z(tag, "pair1")[0], nxt)
        r["top2"] = [np.sort(x)[-2:][::-1].tolist() for x in z(tag, "pair0")]
    for a, b in (("on", "heads"), ("on", "cross-on"), ("on", "cross-heads"),
                 ("cross-on", "heads"), ("cross-heads", "heads")):
        if a in tags and b in tags:
            result[a + "/" + b] = scores(z(a, "next0")[0], z(b, "next0")[0])
    return result


def cache(root, tag):
    path = root / "cache" / tag / "vllm/torch_compile_cache"
    graph, = path.glob("*/rank_0_0/backbone/computation_graph.py")
    factors = read(graph.with_name("cache_key_factors.json"))
    model, = (path / "torch_aot_compile").glob("*/rank_0_0/model")
    # Inspect byte strings in this specific version, never unpickle a cache file.
    data = model.read_bytes()
    fields = data[data.index(b"submodule_bytes"):data.index(b"submodule_bytes_store")]
    mapping = re.findall(rb"submod_(\d+)_\(1, 192\)\x94\x8c@([a-f0-9]{64})", fields)
    result = dict(backend=graph.parents[2].name, aot=model.parents[1].name,
                  source=digest(graph), range=[1, 192], model_bytes=len(data),
                  pieces={i.decode(): v.decode() for i, v in mapping})
    result.update({k: factors[k] for k in ("code_hash", "config_hash", "compiler_hash")})
    steps = read(root / tag / "run.json")
    assert len(mapping) == steps["counters"]["num_backend_compilations"]
    # Size extraction is optional and requires a DEBUG log.
    log = root.parent / "logs" / (tag + ".log")
    if log.exists():
        entries = re.findall(r"collected artifact for submod_(\d+) shape \(1, 192\) \((\d+) bytes\)",
                             log.read_text())
        if entries:
            assert len(entries) == len(mapping)
            result["payload"] = {result["pieces"][i]: int(n) for i, n in entries}
    return result


def timeline(root):
    results = {}
    for tag in ("trace", "trace-exact", "trace-on", "trace-heads"):
        data = read(root / tag / "profile.json")
        assert data["loaded"] == 1
        batches = results[tag] = {}
        for key, times in data["times_ns"].items():
            d = data["device"][key]
            assert len(times) == 21
            batches[key] = dict(
                times_ns=times, median_ms=statistics.median(times) / 1e6,
                p90_ms=sorted(times)[18] / 1e6,
                operations=d["operations"], graph_calls=d["graph_calls"],
                fused=sum(n for op, n in d["kernels"].items() if "fusedqknormrope" in op.lower()))
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "runs/compile")
    p.add_argument("--case", choices=CASES, help="reduce only the selected runs")
    args = p.parse_args()
    r = args.root
    if args.case:
        tags = CASES[args.case]
        missing = [t for t in tags if not (r / t / "run.json").is_file()]
        if missing:
            p.error(f"{args.case} needs run.json for: {', '.join(missing)}")
        data = dict(case=args.case, baseline=tags[0],
                    runs={t: read(r / t / "run.json") for t in tags},
                    numerics=numeric(r, tags))
        dest = r / "summary" / (args.case + ".json")
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(data, indent=2) + "\n")
        print(dest)
        raise SystemExit
    out = r / "summary"
    out.mkdir(exist_ok=True)
    for name, data in (
        ("numerics", numeric(r)), ("timeline", timeline(r)),
        ("index", {t: cache(r, t) for t in ("cold", "small", "exact", "wide", "cut",
                                              "overload", "on", "heads")})):
        (out / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    print(out)
