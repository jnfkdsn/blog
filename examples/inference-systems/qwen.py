"""Run the first three chapters with pinned weights. See README.md for setup."""

import json
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

from engine.qwen import PackedReader
from engine.rows import plan_rows, selected
from checks.contract import checked
from checks.numeric import cache_error, error
from common import REV, directory, load

HERE = Path(__file__).resolve().parent
TOL = dict(atol=1e-3, rtol=1e-5)


def oracle(path, seqs):
    """Transformers, full unpadded sequences, no shared history or row map."""
    model = load(path)

    def full(ids):
        out = model(input_ids=torch.tensor([ids]), use_cache=True)
        return out.logits[0].clone(), [(k[0].clone(), v[0].clone()) for k, v in out.past_key_values]

    return {name: full(ids) for name, ids in seqs.items()}


def segment(past, ids, scores=(), generate=True):
    return dict(past=past, input=ids, score=list(scores), next=generate)


def step(reader, planner, segments, past, ref, *, fault=False, check=True):
    plan = checked(planner, dict(order=list(segments), requests=segments))
    hidden, kv = reader.hidden(plan, past, wrong_origin=fault)
    # The three heads are compared here only. No benchmark inside this check.
    y = reader.project(hidden, plan)
    after = reader.project(hidden, plan, "slice")
    all_rows = reader.project(hidden, plan, "all")
    diff = max((error(y[i], after[i], "projection", **TOL) for i in y), default=0.0)
    record = dict(plan=plan, projected=selected(plan), projection_error=diff)
    if check:
        worst, kv_diff = 0.0, 0.0
        i = 0
        for name, segment_spec in segments.items():
            logits, truth = ref[name]
            start = segment_spec["past"]
            end = start + len(segment_spec["input"])
            subset = [(k[:, :end], v[:, :end]) for k, v in truth]
            kv_diff = max(kv_diff, cache_error(kv[name], subset, **TOL))
            for p in range(start, end):
                worst = max(worst, error(all_rows[i], logits[p], name, **TOL))
                if i in y:
                    worst = max(worst, error(y[i], logits[p], name, **TOL))
                i += 1
        record.update(logit_error=worst, kv_error=kv_diff)
    record["next_ids"] = {n: int(y[i].argmax()) for n, i in plan["next"].items()}
    return plan, y, kv, record


def greedy(reader, ref, prompt, limit, planner):
    history, known, calls = {}, prompt.copy(), []
    for i in range(limit):
        start = 0 if i == 0 else len(known) - 1
        segments = {"A": segment(start, known[start:])}
        _, _, history, info = step(reader, planner, segments, history, ref)
        token = info["next_ids"]["A"]
        if token != int(ref["A"][0][len(known) - 1].argmax()):
            raise AssertionError("greedy output differs")
        known.append(token)
        calls.append(info)
    return calls


def twice(reader, ref, a, b, cut, planner, *, reverse=False, fault=False):
    segments = {"A": segment(0, a), "B": segment(0, b[:cut], [cut], False)}
    if reverse:
        segments = dict(reversed(list(segments.items())))
    plan, y, kv, first = step(reader, planner, segments, {}, ref, fault=fault, check=not fault)
    source = plan["score"][0][2]
    first["log_p"] = float(y[source].log_softmax(-1)[b[cut]])
    first["key_error"] = float((kv["B"][0][0] - ref["B"][1][0][0][:, :cut]).abs().max())
    _, z, _, second = step(reader, planner, {"B": segment(cut, b[cut:])}, kv, ref, check=not fault)
    p = z[second["plan"]["next"]["B"]].softmax(-1)
    second["tv"] = float((p - ref["B"][0][-1].softmax(-1)).abs().sum() / 2)
    return [first, second]


@torch.no_grad()
def run(path, planner):
    cfg = json.loads((HERE / "cases/qwen.json").read_text())
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    a, b = encode(cfg["prompt"]), encode(cfg["other"])
    ab, cut = encode(cfg["prompt"] + cfg["reference"]), cfg["cut"]
    if ab[: len(a)] != a or len(ab) - len(a) != 2 or tok.decode([b[cut]]) != "北京":
        raise ValueError("check tokenizer and segment cut")
    # Derive an independent greedy prefix at full length for the verification.
    model = load(path)
    ids = a.copy()
    for _ in range(cfg["limit"]):
        out = model(input_ids=torch.tensor([ids]), use_cache=False)
        ids.append(int(out.logits[0, -1].argmax()))
    del model, out
    ref = oracle(path, {"A": ids[:-1], "B": b, "R": ab})
    reader = PackedReader(path)
    calls = greedy(reader, ref, a, cfg["limit"], planner)
    early = greedy(reader, ref, a, 2, planner)
    # Last reference token need not be fed in. The first position lacks a predictor.
    targets = list(range(1, len(ab)))
    plan, y, _, score = step(reader, planner, {"R": segment(0, ab[:-1], targets, False)}, {}, ref)
    score["log_p"] = [float(y[i].log_softmax(-1)[ab[t]]) for _, t, i in plan["score"]]
    # Only K/V retained. Replay the original last prompt token on the shorter cache.
    _, _, hist, _ = step(reader, planner, {"A": segment(0, a, (), False)}, {}, ref)
    hist = {"A": [(k[:, :-1], v[:, :-1]) for k, v in hist["A"]]}
    _, _, _, replay = step(reader, planner, {"A": segment(len(a) - 1, a[-1:])}, hist, ref)
    conditions = {
        key: twice(reader, ref, a, b, cut, planner, **options)
        for key, options in [("AB", {}), ("BA", dict(reverse=True)), ("fault", dict(fault=True))]
    }
    if not (
        conditions["fault"][0]["key_error"] > 1
        and conditions["fault"][1]["tv"] > 0.1
        and conditions["AB"][1]["tv"] < 1e-4
    ):
        raise AssertionError("recheck deliberate position error")
    return dict(
        model="Qwen2.5-0.5B",
        revision=REV,
        dtype="FP32 CPU",
        torch=torch.__version__,
        text=cfg,
        prompt=a,
        reference=ab,
        other=b,
        shortened=encode(cfg["prompt"][:-1]),
        calls=calls,
        early=early,
        generated=ids[len(a) :],
        decoded=tok.decode(ids[len(a) :]),
        reference_scores=score,
        replay=replay,
        batches=conditions,
    )


if __name__ == "__main__":
    planner = plan_rows
    if "--planner" in sys.argv:
        i = sys.argv.index("--planner")
        planner = sys.argv[i + 1 :]
        del sys.argv[i:]
    print(json.dumps(run(directory(), planner), ensure_ascii=False, indent=2, allow_nan=False))
