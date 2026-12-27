"""Same SSD inputs and request order. Only change the chunk boundaries."""

import json
import torch
from device import measure, device, pair, relative
from ssd_device import inputs, reference, program, after


def request_plan(lengths, done, m):
    # Transcription of the chunk loop in vLLM v0.11.2 mamba2_attn.py:254-285.
    # Call only with positive-length prefills. "done" is a position, not a packed offset.
    bounds, last, ids = [0], [], []
    for i, (rest, offset) in enumerate(zip(lengths, done, strict=True)):
        assert rest > 0 and offset >= 0
        while rest:
            n = min(rest, m - offset % m)
            bounds.append(bounds[-1] + n)
            ids.append(i)
            offset += n
            rest -= n
        last.append(len(ids) - 1)
    return tuple(torch.tensor(v, dtype=torch.int32) for v in (bounds, last, ids))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    report = dict(device=device(2400))
    for lengths in ([65, 31, 129], [33] * 124 + [4]):
        n = len(lengths)
        data = inputs(lengths)
        ref = reference(data, lengths)
        follow = inputs([1] * n)
        runs, cases = {}, {}
        for name, done in [("grid", None), ("aligned", [0] * n), ("offset", [37] * n)]:
            layout = None if done is None else request_plan(lengths, done, 64)
            f, (bounds, last, ids) = program(data, lengths, 64, layout=layout)
            y, h = f()
            cases[name] = dict(
                blocks=len(ids),
                errors=pair((y, h), ref),
                next=relative(after(follow, h), after(follow, ref[1])),
            )
            if n == 3:
                cases[name].update(bounds=bounds, last=last, requests=ids)
            runs[name] = f
        report[str(n)] = dict(cases=cases, times=measure(runs, repeat=8))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
