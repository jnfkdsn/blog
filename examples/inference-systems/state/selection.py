"""Chapter 22: record the full attention mass of every old page, then replay the decision."""
from argparse import ArgumentParser
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results/state"


def capture(model, archive):
    """Requires the same GPU setup as diagnose.py. Only run the first sample."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoTokenizer
    from collect import Forward, MIB, attend, cases, dense, load
    from history import PAGE, bounds, choose, leading, quota

    net, _, meta = load(model)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    index, ids, _ = next(cases(tok, archive))
    pos = len(ids) - 1
    n = leading(pos)
    groups = {}
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < (pos+32)*112*1024 + 1024*MIB:
        raise MemoryError("insufficient space for dense reference")
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        g = dense(net, ids)

        def probe(layer, query, key, value):
            keys, values = g.store[layer][:, 0, :, :pos+1].unbind()
            keys[:, pos].copy_(key[0])
            values[:, pos].copy_(value[0])
            if layer in (7, 15, 23):
                h, _, d = keys.shape
                q = query.reshape(h, -1, d)
                picks = choose(q, bounds(keys[:, :n]), quota(n))
                scores = (q.double() @ keys.double().transpose(1, 2)) / d**0.5
                # Normalize over ALL positions before extracting the old region.
                masses = scores.softmax(-1)[:, :, :n].unflatten(-1, (-1, PAGE)).sum(-1)
                groups[str(layer)] = dict(chosen=picks.tolist(), mass=masses.tolist())
            return attend(query, keys, values)

        Forward([(g, pos, pos+1)], paged=probe)(net)
    return dict(model={k: meta[k] for k in ("revision", "torch", "transformers", "device")},
                index=index, length=len(ids), width=PAGE, old=n, budget=quota(n), layers=groups)


def best(row, k):
    return set(sorted(range(len(row)), key=row.__getitem__, reverse=True)[:k])


def omitted(row, pages):
    return fsum(v for i, v in enumerate(row) if i not in pages)


def compare(record, original):
    k = record["budget"]
    assert record["index"] == original["index"] == 0
    assert record["layers"].keys() == original["query"].keys()
    for layer, data in record["layers"].items():
        refs = original["query"][layer]
        width = refs["pages"]
        assert width * record["width"] == record["old"] and k == refs["selected"]
        for group, (pair, chosen) in enumerate(zip(data["mass"], data["chosen"], strict=True)):
            assert len(pair) == 2 and len(set(chosen)) == len(chosen) == k
            assert all(0 <= i < width for i in chosen)
            # Equal weight for each query head. Minimize their SUM of omissions.
            both = best([x+y for x, y in zip(*pair, strict=True)], k)
            private = [best(row, k) for row in pair]
            errors = []
            for h, row in enumerate(pair):
                assert len(row) == width and all(isfinite(x) and x >= 0 for x in row)
                assert fsum(row) <= 1+1e-12
                scores = [omitted(row, pages) for pages in (private[h], both, set(chosen))]
                assert scores[0] <= min(scores[1:]) + 1e-12
                ref = refs["select"]["mass"][group*2+h]
                if not isclose(scores[2], ref, abs_tol=1e-10, rel_tol=0):
                    raise ValueError(f"input or numerical path changed at {layer}/{group}/{h}")
                errors.append(scores)
            assert sum(e[1] for e in errors) <= sum(e[2] for e in errors)+1e-12
            yield layer, group, len(private[0] | private[1]), errors


def report(record, original):
    pairs = list(compare(record, original))
    errors = [e for _, _, _, pair in pairs for e in pair]
    caps = [v for q in original["query"].values() for v in q["select"]["certificate"]]
    assert len(errors) == len(caps) == 48
    print("sample", record["index"], "length", record["length"], "old pages",
          record["old"]//record["width"], "budget", record["budget"])
    for name, row in zip(("individual", "shared", "index", "certificate"),
                         [*zip(*errors), caps], strict=True):
        print(name, "mean", round(mean(row), 8), "min", round(min(row), 8),
              "max", round(max(row), 8), "within 1/5/10%",
              [sum(x <= limit for x in row) for limit in (.01, .05, .1)])
    counts = [n for _, _, n, _ in pairs]
    print("union of two private choices, min/max pages", min(counts), max(counts))
    print("heads with more loss at the shared optimum than with the index",
          sum(e[1] > e[2] + 1e-12 for e in errors))
    print("zero-based layer/group, private union, two heads (individual, shared, index)")
    for layer, group, size, pair in pairs:
        print(layer, group, size, [[round(x, 7) for x in row] for row in pair])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs=2, metavar=("MODEL", "ARCHIVE"))
    parser.add_argument("--pages", type=Path, default=ROOT/"page_mass.json")
    parser.add_argument("--heads", type=Path, default=ROOT/"diagnose.json")
    args = parser.parse_args()
    if args.capture:
        print(json.dumps(capture(*args.capture), allow_nan=False, separators=(",", ":")))
    else:
        report(json.loads(args.pages.read_text()), json.loads(args.heads.read_text()))
