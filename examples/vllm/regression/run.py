"""One process per condition. Never turn a diagnostic run into a timing sample."""

import argparse
from pathlib import Path
import json
from engine import BASE, MODES, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=("observe", "time", "timeline", "pressure", "load", "paired")
    )
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("budget", choices=("fixed", "total"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--root", type=Path, default=BASE / "runs/regression")
    parser.add_argument(
        "--partial",
        action="store_true",
        help="pressure and load only: disable the full-input admission check",
    )
    a = parser.parse_args()
    if (a.partial and a.task not in ("pressure", "load")) or (
        a.task == "paired" and a.mode != "guard"
    ):
        parser.error("Use paired with guard, and --partial only with pressure or load.")
    key = f"{a.task}-{a.mode}-{a.budget}"
    if a.partial:
        key += "-partial"
    root = a.root.resolve()
    out = root / key
    out.mkdir(parents=True)
    e, data = start(
        a.model,
        a.mode,
        a.budget,
        root,
        a.task in ("observe", "pressure"),
        not a.partial,
    )
    try:
        print("engine", data, flush=True)
        if a.task == "observe":
            from observe import Observer

            data["events"] = Observer(e, out).run()
        else:
            from measure import measure

            measure(e, data, a.task, out)
        (out / "run.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )
        print("completed", key)
    finally:
        e.engine_core.shutdown()


if __name__ == "__main__":
    main()
