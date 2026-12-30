"""Corrupt copies of the two teaching records. No files, processes or tensors change."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import read
from collectives import read as comm

HERE = Path(__file__).resolve().parent


def attempt(check, data, name, field):
    try:
        with redirect_stdout(StringIO()):
            check(data)
    except AssertionError as error:
        # A different failed check is not evidence for this particular guard.
        if field not in str(error):
            raise
        print(name, "rejected:", error)
        return True
    print(name, "unexpectedly accepted")
    return False


def main():
    fixture = HERE / "results/fixture.json"
    rows = HERE / "collectives/results/rows.json"
    with redirect_stdout(StringIO()):
        read.check(read.read(fixture))
        comm.rows(read.read(rows))
    print("unaltered records accepted")
    tests = []

    data = read.read(fixture)
    data["free"][1]["steps"][0]["first_down"]["residual"][0] += 1
    tests.append(attempt(read.check, data, "rank 1 residual", "replica"))
    for offset in (-1, 1):
        data = read.read(fixture)
        data["fixed"][1]["channels"][0] += offset
        tests.append(attempt(read.check, data, f"channel offset {offset}", "channels"))

    data = read.read(rows)
    data[1][3]["slots"][0] = 3  # A left, but its old slot still exists.
    tests.append(attempt(comm.rows, data, "wrong local slot", "slots"))

    data = read.read(rows)
    for rank in data:
        for entry in rank[3:6]:
            for key in ("plan", "rows"):
                entry[key][entry[key].index("B:7")] = "B:6"
    tests.append(attempt(comm.rows, data, "both replay B:6", "plan"))

    data = read.read(rows)
    for rank in data:
        rank[4]["group_seq"] = 3
    tests.append(attempt(comm.rows, data, "both repeat sequence 3", "group_seq"))

    # Even the aggregate and expected values stay unchanged.
    data = read.read(rows)
    data[0][4]["part"][0] += 1
    data[1][4]["part"][0] -= 1
    tests.append(attempt(comm.rows, data, "compensating contributions", "part"))
    if not all(tests):
        raise SystemExit("missed a corruption")


if __name__ == "__main__":
    main()
