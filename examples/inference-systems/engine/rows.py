"""The only input to the planner is the ordered set of current segments."""


def plan_rows(order, requests):
    if len(order) != len(requests) or set(order) != set(requests):
        raise ValueError("each request must occur once")
    rows, scores, next_rows = [], [], {}
    for name in order:
        segment = requests[name]
        start, inputs = segment["past"], segment["input"]
        if start < 0 or not inputs:
            raise ValueError("expected nonempty inputs and nonnegative past length")
        base = len(rows)
        rows.extend([name, start + i, token] for i, token in enumerate(inputs))
        for target in segment["score"]:
            # The target can be known even when it is just outside this segment.
            source = target - 1
            if not start <= source < start + len(inputs):
                raise ValueError(f"{name} target {target} needs missing position {source}")
            scores.append([name, target, base + source - start])
        if segment["next"]:
            next_rows[name] = len(rows) - 1
    return {"rows": rows, "score": scores, "next": next_rows}


def selected(plan):
    return sorted(set(plan["next"].values()) | {i for _, _, i in plan["score"]})


def layout(plan):
    """Logical dense view. The real-weight example does not allocate this mask."""
    queries = [(r, p) for r, p, _ in plan["rows"]]
    ends = {r: p + 1 for r, p in queries}
    keys = [(r, p) for r, end in ends.items() for p in range(end)]
    q_offsets, k_offsets = [0], [0]
    for name, end in ends.items():
        q_offsets.append(q_offsets[-1] + sum(r == name for r, _ in queries))
        k_offsets.append(k_offsets[-1] + end)
    mask = [[int(a == b and j <= i) for b, j in keys] for a, i in queries]
    return dict(keys=keys, q_offsets=q_offsets, k_offsets=k_offsets, mask=mask)
