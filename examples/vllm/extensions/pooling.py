"""Qwen3 Embedding and Reranker on the V2 pooling path."""

from shared import BASE, save, runner, options, hook
import torch
from pathlib import Path
import argparse
from vllm import LLM

query = "What is the capital of China?"
docs = [
    "Beijing is the capital of China.",
    "A compiler can turn a source program into machine instructions.",
]
instruction = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
inputs = [instruction + query] + docs


def run(llm, root, case, template):
    r = runner(llm)
    m = r.get_model()
    frames = []
    by_request = {}
    stock = {}
    centers = {}

    def pool(call, hidden_states, input_batch, req_states):
        b = input_batch
        v, mask = call(hidden_states, b, req_states)
        offsets = b.query_start_loc_np[: b.num_reqs + 1].tolist()
        rows = []
        for i, k in enumerate(b.req_ids):
            a, z = offsets[i : i + 2]
            uid = by_request.setdefault(k, len(by_request))
            x = hidden_states[a:z].detach().clone().float().cpu()
            stock.setdefault(uid, []).append(x)
            rec = dict(
                uid=uid,
                n=z - a,
                ids=b.input_ids[a:z].tolist(),
                start=int(b.positions[a]),
                slot=int(b.idx_mapping_np[i]),
                end=z - 1,
                done=bool(mask[i]),
            )
            if v[i] is not None:
                rec["width"] = v[i].numel()
                if case == "score":
                    rec["raw_score"] = v[i].item()
            if mask[i]:
                centers[uid] = v[i].float().flatten().detach().cpu()
            rows.append(rec)
        frames.append(rows)
        return v, mask

    hook(r.pooling_runner, "pool", pool)

    def issue(prompts):
        if case == "score":
            return [
                x.outputs.score
                for x in llm.score(
                    query, prompts, chat_template=template, use_tqdm=False
                )
            ]
        return [x.outputs.embedding for x in llm.embed(prompts, use_tqdm=False)]

    tests = docs if case == "score" else inputs
    whole = issue(tests)
    print("model", type(m), m.pooler)
    # Identify requests by input, independently of the outputs under test.
    batches = len(frames)
    solos = [issue([i])[0] for i in tests]
    result = dict(
        model=type(m).__name__,
        runner=type(r).__module__,
        batches=batches,
        frames=frames,
        split=[],
        tokens=[],
        solo=[],
    )
    if case == "embed":
        issue(["database " * 85])
    if case == "score":
        word = llm.get_tokenizer()
        idx = [word.convert_tokens_to_ids(z) for z in ("no", "yes")]
        no, yes = m.model.embed_tokens.weight[idx].detach().float().cpu()
        row = m.score.weight.detach().float().flatten().cpu()
        result["pair"] = dict(
            ids=idx,
            dtype=str(m.score.weight.dtype),
            peak=float((row - (yes - no)).abs().max()),
        )

    def asrows(a):
        return torch.tensor(a).reshape(len(tests), -1)

    for uid in sorted(centers):
        prev = torch.cat(stock[uid], 0)
        actual = centers[uid]
        ids = sum([v["ids"] for f in frames for v in f if v["uid"] == uid], [])
        result["tokens"].append(llm.get_tokenizer().decode(ids))
        x = prev[-1]
        if case == "score":
            l = [float(x @ w) for w in [no, yes, row]]
            rec = dict(logits=l, actual=float(actual[0]))
        else:
            reduced = x if case == "embed" else prev.mean(0)
            unit = reduced / reduced.norm()
            rec = dict(
                norm=float(actual.norm()),
                last=float(x.norm()),
                manual=float((unit - actual).abs().max()),
                other=float(
                    ((prev.mean(0) / prev.mean(0).norm()) - x / x.norm()).abs().max()
                ),
            )
        if uid < len(tests):
            diffs = (asrows(whole) - actual).abs().amax(1)
            [which] = [
                i for i, text in enumerate(tests) if text in result["tokens"][-1]
            ]
            rec.update(index=which, api_error=float(diffs[which]))
        result["split"].append(rec)
    result["solo"] = (asrows(whole) - asrows(solos)).abs().amax(1).tolist()
    if case != "score":
        # One independent request per call, in caller order. Keep actual solo
        # vectors so a swap of complete API rows remains visible offline.
        result["independent"] = [
            dict(
                ids=sum(
                    [
                        row["ids"]
                        for f in frames
                        for row in f
                        if row["uid"] == len(tests) + i
                    ],
                    [],
                ),
                vector=v,
            )
            for i, v in enumerate(solos)
        ]
    result["values"] = whole
    save(root, case, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["embed", "score", "mean"])
    p.add_argument("model", type=Path)
    p.add_argument("--template", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    cfg = options(
        a.model,
        runner="pooling",
        enable_chunked_prefill=a.case != "mean",
        max_num_batched_tokens=256 if a.case == "mean" else 64,
    )
    if a.case == "score":
        cfg.update(
            hf_overrides=dict(
                architectures=["Qwen3ForSequenceClassification"],
                classifier_from_token=["no", "yes"],
                is_original_qwen3_reranker=True,
            )
        )
    if a.case == "mean":
        from vllm.config import PoolerConfig

        cfg["pooler_config"] = PoolerConfig(seq_pooling_type="MEAN")
    llm = LLM(**cfg)
    try:
        run(llm, a.root, a.case, a.template.read_text() if a.template else None)
    finally:
        llm.llm_engine.engine_core.shutdown()
