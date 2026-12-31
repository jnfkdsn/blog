"""Corrupt copies of the teaching records. No files, processes or tensors change."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import read
from collectives import read as comm
from decode.read import check as check_pipeline, pair_records
from context.read import verify_move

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

    def pair():
        return [read.read(HERE / f"decode/results/{i}.json") for i in range(2)]

    def move():
        return read.read(HERE / "context/results/qwen.json")

    with redirect_stdout(StringIO()):
        pair_records(pair())
        verify_move(move())
    for rank in (0, 1):
        data = pair()
        before = data[rank]["sequence"]["before_norm"]
        before["reduced"][0][0] += 1
        before["residual"][0][0] -= 1  # Same sum and RMSNorm.
        tests.append(
            attempt(pair_records, data, f"rank {rank} compensated sum", "reduced")
        )
        data = pair()
        data[rank]["sequence"]["before_norm"]["u"][0][0] *= 2
        tests.append(attempt(pair_records, data, f"rank {rank} pre-norm", "u"))
    data = pair()
    # Busy periods keep their lengths, but no longer overlap.
    early, late = sorted((row["arrival"][0] for row in data))
    early[:] = [late[0] - 1000 - (early[1] - early[0]), late[0] - 1000]
    tests.append(attempt(pair_records, data, "returned before peer entered", "arrival"))
    pipeline = read.read(HERE / "decode/results/qwen.json")
    with redirect_stdout(StringIO()):
        check_pipeline(pipeline)
    pipeline["independent"]["kv_rel"] = 0.3
    tests.append(attempt(check_pipeline, pipeline, "bad cache vs dense", "kv_rel"))
    data = move()
    data["tokens"]["duplicate"][0] = data["steps"][0]["greedy"][3] = 831
    tests.append(attempt(verify_move, data, "ahead of migration", "prefill choices"))
    data = move()
    data["steps"][1]["same_prefix"] = 0.0008
    tests.append(attempt(verify_move, data, "incompatible distances", "TV triangle"))
    data = move()
    data["prompt"][-1] = -1
    tests.append(attempt(verify_move, data, "negative input", "prompt range"))
    data = move()
    data["tokens"]["duplicate"][1] = data["steps"][1]["greedy"][3] = 151936
    tests.append(attempt(verify_move, data, "output outside vocabulary", "token range"))
    data = move()
    data["writes"][0][-1] ^= 1
    tests.append(attempt(verify_move, data, "neighbor slot", "writes"))
    data = move()
    data["steps"][2]["traffic"].reverse()
    tests.append(attempt(verify_move, data, "same total, wrong direction", "traffic"))
    if not all(tests):
        raise SystemExit("missed a corruption")


if __name__ == "__main__":
    main()
