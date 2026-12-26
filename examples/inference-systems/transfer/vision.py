"""Recompute the geometry, state sizes and wall-clock summaries of Qwen3.5."""

import json
from statistics import median

from trial_files import DATA


def main():
    data = json.loads((DATA / "vision.json").read_text())
    print(data["gpu"], data["torch"], data["transformers"])
    for name, item in data["cases"].items():
        h, w = item["pixels"]
        p = (h // 16) * (w // 16)
        rows = p // 4
        length = 24 + 2 * bool(h) + rows
        assert p == item["patches"] and rows == item["merged"] and length == len(item["ids"])
        if h:
            delta = max(h, w) // 32 - rows
            assert item["delta"] == delta and item["next_pos"] == length + delta
            assert item["equal_fields"] == 48 and item["feature"] == rows * 1024 * 2
        st = item["state"]
        assert st["keys"] == st["values"] == length * 6144
        assert st["conv_states"] == 864 * 1024 and st["recurrent_states"] == 9 * 2**20
        print(
            name,
            h,
            w,
            "patches",
            p,
            "rows",
            rows,
            "total",
            length,
            "next",
            item.get("next_pos", "-"),
            "feature KiB",
            item.get("feature", 0) // 1024,
            "KV KiB",
            length * 12,
            item["answer"],
        )
        for path, values in item["ms"].items():
            assert len(values) == 9 and min(values) > 0
            print(
                f"  {path} ms min/median/max {min(values):.2f} {median(values):.2f} {max(values):.2f}"
            )
        if "stale_tv" in item:
            print("  stale", item["stale_answer"], "TV", round(item["stale_tv"], 7))
    assert data["cases"]["wide"]["ids"] == data["cases"]["blue"]["ids"]
    probe = json.loads((DATA / "coordinates.json").read_text())
    for name, item in probe["cases"].items():
        if not item["merged"]:
            continue
        base = data["cases"][name]
        assert item["ids"] == base["ids"] and item["state"] == base["state"]
        assert item["equal_successor"] and item["equal_logits"]
        print(name, "state dtypes", sorted(set(item["types"].values())))
        for trial in item["tests"]:
            assert trial["equal_before"] == 48
            print(
                f"  P(top) {trial['confidence']}, P(id {trial['max_index']}) {trial['at_max']}"
            )
            print(
                f"  next {item['next_pos']} -> {trial['position']}, TV {trial['tv']:.3g}, max logit change {trial['max_abs']:.6f}, top {trial['top']}"
            )


if __name__ == "__main__":
    main()
