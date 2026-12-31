"""Replay the Ch.21 and Ch.26 byte counts, then a separate E/P/D timeline."""
import json
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def joint(limit, segment):
    history = json.loads((ROOT/"context/results/qwen.json").read_text())
    experts = json.loads((ROOT/"experts/results/routes.json").read_text())
    unit = history["layers"]*2*history["dim"]*4
    forward, reverse = [n//unit for n in history["sent"]]
    assert [forward*unit, reverse*unit] == history["sent"]
    source = len(history["prompt"])*history["heads"]//2
    fixed = source + history["reserved"][0]//unit
    scratch = ceil((forward+reverse)/history["layers"])
    picks = sum(experts["picks"], [])
    count = sum(any(e >= 128 for e in row) for row in picks)
    stride = experts["hidden"]*4
    batches = [min(segment, count-i) for i in range(0, count, segment)]
    ticks = [ceil(n*stride/unit) for n in batches]
    assert (unit, source, fixed, scratch, count) == (28672,108,236,4,16)
    assert limit >= fixed + max(scratch, max(ticks))
    # Policy reserves space for the largest expert segment until all are sent.
    exclusive = fixed + scratch + max(ticks) > limit
    start = max(forward, reverse) if exclusive else forward
    arrival = start + sum(ticks)
    token = max(forward, reverse)+4+8
    return batches, start, arrival, token, arrival <= 60 and token <= 72


def second(admit):
    # Separate illustrative request. Time 0 is the arrival of the two images.
    image2, image1 = 2+1, 6+1
    first = max(image1+3, image2)+2
    front = first+3
    competing = max(front, 14)+2
    back = competing+3
    assert competing <= 17
    start = first
    old = [start]
    while start < admit or start < front:
        start += 3
        old.append(start)
    end = max(start+2, back)+2
    return first, end, end-first, old+[end]


if __name__ == "__main__":
    for cap, size in [(242,16), (245,16), (242,7)]:
        print("joint", cap, size, joint(cap,size))
    for admit in (15,18,20):
        print("earliest admission", admit, second(admit))
