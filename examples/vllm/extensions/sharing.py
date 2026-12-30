"""One adapter, different requests and progress. Single process, synchronous, no drafts."""

from pathlib import Path
import argparse
from shared import BASE, delta, options, hook, runner, save
from adapters import fixtures, IDS
from vllm import LLM, SamplingParams
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind
import torch

plans = {
    "A": (22, IDS * 4 + [41], 3),
    "B": (22, list(reversed(IDS[:7])), 2),
    "C": (11, IDS[2:] + [67], 4),
}
# The primer shares exactly the first two 16-token pages of A.
primer = (22, plans["A"][1][:32] + [37], 1)


def run(llm, requests, root):
    e = llm.llm_engine
    r = runner(llm)
    names = {}
    refs = {}
    actual = {}
    out = {}
    hits = {}
    events = []
    progress = {}

    def submit(name, plan):
        key, ids, limit = plan
        msg = parse_model_prompt(
            e.vllm_config.model_config, dict(prompt_token_ids=ids.copy())
        )
        (item,) = e.renderer.render_cmpl([msg], e.renderer.default_cmpl_tok_params)
        uid = e.add_request(
            name,
            item,
            SamplingParams(
                max_tokens=limit,
                temperature=0,
                ignore_eos=True,
                detokenize=False,
                output_kind=RequestOutputKind.DELTA,
            ),
            lora_request=requests[key],
        )
        names[uid] = name
        progress[uid] = 0
        out[name] = []

    def mapping(call, req_ids, idx_mapping, num_scheduled_tokens, num_logits):
        z = call(req_ids, idx_mapping, num_scheduled_tokens, num_logits)
        assert all(n == 1 for n in num_logits)
        events.append(
            dict(
                owners=[names[k] for k in req_ids],
                slots=idx_mapping.tolist(),
                head=list(map(int, z[0])),
                tokens=list(map(int, z[1])),
                counts=num_scheduled_tokens.tolist(),
                rounds=[progress[k] for k in req_ids],
            )
        )
        for k in req_ids:
            progress[k] += 1
        return z

    def logits(call, *args, **kwargs):
        y = call(*args, **kwargs)
        frame = events[-1]
        frame.update(errors=[], opposite=[], winners=y.argmax(-1).tolist())
        for n, i, row in zip(
            frame["owners"], frame["rounds"], y.detach().cpu().float(), strict=True
        ):
            if n.startswith("solo"):
                refs[n[-1], i] = row.clone()
            elif n != "prime":
                actual[n, i] = row.clone()

                def error(target):
                    ref = refs[target, i]
                    finite = torch.isfinite(ref)
                    assert torch.equal(finite, torch.isfinite(row))
                    return delta(row[finite], ref[finite])["rel"]

                frame["errors"].append(error(n))
                other = {"A": "B", "B": "A"}.get(n)
                frame["opposite"].append(error(other) if (other, i) in refs else None)
        return y

    def tick():
        before = len(events)
        for item in e.step():
            name = item.request_id
            hits[name] = item.num_cached_tokens
            out[name].extend(map(int, item.outputs[0].token_ids))
        assert len(events) == before + 1

    def drain():
        for _ in range(10):
            if not e.has_unfinished_requests():
                return
            tick()
        raise AssertionError("Unfinished work")

    hook(r.lora_state, "make_lora_inputs", mapping)
    hook(r.get_model(), "compute_logits", logits)
    for n, p in plans.items():
        assert llm.reset_prefix_cache()
        submit("solo" + n, p)
        drain()
    assert llm.reset_prefix_cache()
    submit("prime", primer)
    drain()
    events.clear()
    submit("C", plans["C"])
    tick()
    for n in ("A", "B"):
        submit(n, plans[n])
    drain()
    assert hits["A"] == 32
    assert all(out[n] == out["solo" + n] for n in plans)
    assert actual.keys() == refs.keys()
    with (root / "shared.pt").open("xb") as fp:
        torch.save((actual, refs), fp)
    save(
        root, "shared", inputs=plans, prime=primer, hit=hits, events=events, outputs=out
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["shared"])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    _, requests = fixtures(a.root / "shared")
    llm = LLM(
        **options(
            a.model,
            enable_lora=True,
            skip_tokenizer_init=True,
            max_loras=2,
            max_cpu_loras=3,
            max_lora_rank=8,
            enable_prefix_caching=True,
            lora_target_modules=["q_proj"],
        )
    )
    try:
        run(llm, requests, a.root)
    finally:
        llm.llm_engine.engine_core.shutdown()
