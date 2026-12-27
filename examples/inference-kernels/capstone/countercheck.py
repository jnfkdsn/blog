"""Negative controls on the 169-page case. Never use their timings as measurements."""
from fixture import Plan, Scene, metrics, preflight, sample_checked, save, torch


def demonstrate():
    # Same lengths and seed as the second row in balance.py.
    preflight(900)
    torch.manual_seed(889)
    s = Scene([2695, 531, 544, 541, 529, 515])
    ids = range(6)
    refs = [s.oracle(i) for i in ids]
    plan = Plan(s, ids, dict(fixed_split_size=54))
    _, good = sample_checked({"ok":plan}, refs, rounds=3)

    # Change only the page indices for a second wrapper. The first one
    # already owns its index tensors. Both keep the same q and page pool.
    s.tables[0][0], s.tables[1][0] = s.tables[1][0], s.tables[0][0]
    wrong = Plan(s, ids, dict(fixed_split_size=54))
    assert wrong.desc == plan.desc
    y, z = wrong.call()
    errors = [metrics(y[i],z[i],refs[i])["y"] for i in ids]
    assert min(errors[:2]) > .005 and max(errors[2:]) < .005

    # Insert a device operation only into the graph. Both direct calls
    # retain the original inputs, page table and implementation.
    fast = plan.fast
    def taint():
        y = fast()
        if torch.cuda.is_current_stream_capturing():
            y[1,0,0] += 1
        return y
    plan.fast = taint
    try:
        sample_checked({"bad_replay":plan}, refs, rounds=3)
    except AssertionError as exc:
        name, i, err = exc.args[0]
        assert name == "bad_replay" and i == 1
        assert err["run_bits"] == 0 and err["run"] < .005
        assert err["replay_bits"] == 1 and err["replay"] > .005
        save("countercheck", clean=good["ok"], swapped=errors, replay_row=i, errors=err)
        print("swapped page errors",errors,"replay row",i,err)
    else:
        raise AssertionError("expected the captured graph change to fail")


if __name__ == "__main__":
    with torch.inference_mode():
        demonstrate()
