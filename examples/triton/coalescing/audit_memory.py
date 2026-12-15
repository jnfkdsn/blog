"""Enumerate lane addresses and compare predicted requests/sectors with NCU."""
import argparse
import json
from pathlib import Path


def addresses(variant, write=False):
    """One inner list is one warp instruction's accessed FP32 element indices."""
    requests = []
    vector = variant == "coalesced" or (write and variant != "initial")
    for warp in range(4):
        for step in range(2 if vector else 8):
            access = []
            for lane in range(32):
                for slot in range(4 if vector else 1):
                    if variant == "initial":
                        i, j = warp + 4 * step, lane
                    elif write:
                        i, j = lane // 8 + 4 * warp + 16 * step, 4 * (lane % 8) + slot
                    elif variant == "coalesced":
                        i, j = 4 * (lane % 8) + slot, lane // 8 + 4 * warp + 16 * step
                    else:
                        i, j = lane, warp + 4 * step
                    access.append(32 * i + j if write else i + 32 * j)
            requests.append(access)
    return requests


def model():
    predictions = {}
    for variant in ("initial", "coalesced", "weak_alignment"):
        row = {}
        for write, label in ((False, "load"), (True, "store")):
            requests = addresses(variant, write)
            flat = [index for r in requests for index in r]
            assert sorted(flat) == list(range(1024))
            row[f"{label}_requests"] = len(requests)
            row[f"{label}_sectors"] = sum(len({index * 4 // 32 for index in r}) for r in requests)
        predictions[variant] = row
    return predictions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    predicted = model()
    checked = 0
    if args.results:
        counters = json.loads((args.results / "counters.json").read_text())
        for row in counters["rows"]:
            for name, per_tile in predicted[row["variant"]].items():
                assert row[name] == per_tile * row["tiles"], (row, name, per_tile)
            assert row["l2_read_miss_sectors"] <= row["l2_read_sectors"]
            checked += 1
        report = json.loads((args.results / "measure.json").read_text())
        assert len(report["checks"]) == 45
        assert all(r["exact"] and r["guards"] for r in report["checks"])
        for row in report["timing"]:
            assert row["read_plus_write_bytes"] == row["input_mib"] * (1 << 21)
    print(json.dumps({"per_CTA_predictions": predicted, "profiled_launches_checked": checked}, indent=2))


if __name__ == "__main__":
    main()
