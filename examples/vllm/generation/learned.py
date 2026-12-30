"""Two local Qwen3 checkpoints, a single V2 runner and a replicated draft cache."""

import argparse
import hashlib
from copy import copy
import json
from pathlib import Path

from capture import (
    EngineArgs,
    LLMEngine,
    RequestOutputKind,
    SamplingParams,
    hook,
    torch,
    vllm,
)


from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.renderers.inputs.preprocess import parse_model_prompt


def digest(x):
    return hashlib.sha256(
        x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


class Pair:
    def __init__(self, engine):
        self.engine = engine
        self.runner = (
            engine.engine_core.engine_core.model_executor.driver_worker.model_runner
        )
        self.draft = self.runner.speculator
        assert type(self.draft).__name__ == "StandaloneARSpeculator"
        assert not self.runner.rejection_sampler.use_block_verification
        self.cache = self.draft.draft_logits
        assert self.cache.row_mapping is None
        self.names = {}
        self.steps = []
        hook(self.runner, "prepare_attn", self.layout)
        hook(self.runner.rejection_sampler, "_verify", self.verify)
        hook(self.runner, "postprocess_sampled", self.post)
        hook(self.draft, "_run_model", self.forward)
        hook(self.draft, "compute_draft_logits", self.scores)
        hook(self.draft, "propose", self.propose)

    def layout(self, call, b):
        n = b.num_reqs
        self.cur = dict(
            names=[self.names[k] for k in b.req_ids],
            slots=b.idx_mapping[:n].clone(),
            starts=b.query_start_loc_np[: n + 1].tolist(),
            ids=b.input_ids[: b.num_tokens].clone(),
            pos=b.positions[: b.num_tokens].clone(),
            forward=[],
            scores=[],
        )
        self.steps.append(self.cur)
        return call(b)

    def verify(
        self,
        call,
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        host_slots,
        expanded,
        local,
        upper,
    ):
        assert draft_logits is self.cache
        snap = draft_logits.values[idx_mapping.long()].clone()
        result = call(
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            host_slots,
            expanded,
            local,
            upper,
        )
        self.cur.update(
            q=snap,
            p=result[0].clone(),
            verify_slots=idx_mapping.clone(),
            draft_ids=draft_sampled.clone(),
            offsets=cu_num_logits.clone(),
        )
        # Negative control: replay only batch two, using a private snapshot.
        # Keep request seeds, positions, proposed IDs and target scores fixed.
        if len(self.steps) == 2:
            sampler = self.runner.sampler
            st = sampler.sampling_states
            self.cur["controls"] = {}
            for tag, rows in [("same", snap), ("swap", snap.flip(0))]:
                temp = copy(draft_logits)
                temp.values = torch.zeros_like(draft_logits.values)
                temp.values[idx_mapping.long()] = rows
                y, n = rejection_sample(
                    result[0].clone(),
                    temp,
                    draft_sampled,
                    cu_num_logits,
                    pos,
                    idx_mapping,
                    expanded,
                    local,
                    st.temperature.gpu,
                    st.seeds.gpu,
                    2,
                    use_fp64=sampler.use_fp64_gumbel,
                    draft_temperature=st.draft_temperature.gpu,
                )
                self.cur["controls"][tag] = (y, n)
        return result

    def post(self, call, idx, tokens, valid, rejected, *args, **kw):
        call(idx, tokens, valid, rejected, *args, **kw)
        self.cur.update(
            sample=tokens.clone(),
            length=valid.clone(),
            rejected=rejected.clone(),
            computed=self.runner.req_states.num_computed_tokens.gpu[idx.long()].clone(),
        )

    def forward(self, call, input_ids, positions, *args, **kw):
        self.cur["forward"].append(dict(ids=input_ids.clone(), pos=positions.clone()))
        if len(self.cur["forward"]) == 1:
            self.cur["last"] = self.draft.last_token_indices[
                : len(self.cur["names"])
            ].clone()
        return call(input_ids, positions, *args, **kw)

    def scores(self, call, *args, **kw):
        z = call(*args, **kw)
        self.cur["scores"].append(z.clone())
        return z

    def propose(self, call, *args, **kw):
        ids = call(*args, **kw)
        self.cur["width"] = kw["num_speculative_tokens"]
        self.cur["draft"] = ids.clone()
        self.cur["saved"] = self.cache.values[self.cur["slots"].long()].clone()
        return ids

    def run(self):
        inputs, outputs = {}, {}
        for name, seed, text in [
            ("A", 131, "The best way to learn a new programming language is to"),
            ("B", 241, "One rainy day"),
        ]:
            ids = self.engine.renderer.tokenizer.encode(text, add_special_tokens=False)
            params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seed=seed,
                ignore_eos=True,
                max_tokens=8,
                output_kind=RequestOutputKind.DELTA,
            )
            msg = parse_model_prompt(
                self.engine.vllm_config.model_config, dict(prompt_token_ids=ids)
            )
            (prompt,) = self.engine.renderer.render_cmpl(
                [msg], self.engine.renderer.default_cmpl_tok_params
            )
            uid = self.engine.add_request(name, prompt, params)
            self.names[uid] = name
            inputs[name] = dict(text=text, ids=ids, seed=seed)
            outputs[name] = []
        while self.engine.has_unfinished_requests():
            for o in self.engine.step():
                outputs[o.request_id].extend(o.outputs[0].token_ids)
        torch.cuda.synchronize()
        return dict(
            inputs=inputs,
            outputs=outputs,
            steps=self.reduce(),
            version=vllm.__version__,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cache_shape=list(self.cache.values.shape),
            cache_dtype=str(self.cache.values.dtype),
            speculator=type(self.draft).__name__,
        )

    def reduce(self):
        batches = []
        for t, r in enumerate(self.steps):
            # Do not export the uninitialized tail of a variable-length sample.
            def trim(x, n):
                return [v[: int(k)].tolist() for v, k in zip(x, n, strict=True)]

            b = {k: r[k] for k in ("names", "starts", "width")}
            b.update(
                {
                    k: r[k].tolist()
                    for k in (
                        "ids",
                        "pos",
                        "slots",
                        "rejected",
                        "computed",
                        "last",
                        "draft",
                    )
                }
            )
            b["sample"] = trim(r["sample"], r["length"])
            b["forward"] = [{k: v.tolist() for k, v in f.items()} for f in r["forward"]]
            scores = torch.stack(r["scores"], dim=1)
            # Even width=0 runs the expanded forward and writes column zero.
            # Save what ran; do not expose the unused tail of the buffer.
            assert scores.shape[1] == max(1, r["width"])
            saved = r["saved"][:, : scores.shape[1]]
            b["produced"] = [[digest(v) for v in row] for row in scores]
            b["saved"] = [[digest(v) for v in row] for row in saved]
            assert b["saved"] == b["produced"]
            if t:
                b.update(
                    {k: r[k].tolist() for k in ("draft_ids", "offsets", "verify_slots")}
                )
                b["read"] = [[digest(v) for v in row] for row in r["q"]]
                b["checks"] = []
                for i, name in enumerate(b["names"]):
                    prev = batches[-1]
                    assert b["read"][i] == prev["saved"][prev["names"].index(name)]
                    start = b["offsets"][i]
                    checks = []
                    for j, token in enumerate(b["sample"][i][:2]):
                        # Temperature one, no top-k or top-p truncation.
                        x = b["draft_ids"][start + j + 1]
                        p = r["p"][start + j].double().softmax(-1)
                        q = r["q"][i, j].double().softmax(-1)
                        z = float((p - q).clamp_min(0).sum())
                        item = dict(
                            x=x,
                            y=token,
                            px=float(p[x]),
                            qx=float(q[x]),
                            py=float(p[token]),
                            qy=float(q[token]),
                            mass=z,
                        )
                        if t == 1:
                            other = r["q"][1 - i, j].double().softmax(-1)
                            item["other_qx"] = float(other[x])
                        checks.append(item)
                    b["checks"].append(checks)
                if "controls" in r:
                    b["controls"] = {
                        key: trim(y, n) for key, (y, n) in r["controls"].items()
                    }
                    assert b["controls"]["same"] == b["sample"]
            if self.archive:
                # Only actual rows of model and verifier scores, on CPU.
                torch.save(
                    dict(
                        scores=scores.cpu(),
                        saved=saved.cpu(),
                        **{k: r[k].cpu() for k in ("p", "q") if k in r},
                    ),
                    self.archive / f"batch-{t + 1}.pt",
                )
            batches.append(b)
        return batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tensors",
        action="store_true",
        help="keep the full score tensors for local comparison",
    )
    p.add_argument("target", type=Path)
    p.add_argument("draft", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs/generation",
    )
    a = p.parse_args()
    assert vllm.__version__ == "0.36.0" and torch.cuda.is_available()
    assert (a.target / "tokenizer.json").read_bytes() == (
        a.draft / "tokenizer.json"
    ).read_bytes()
    a.out.mkdir(exist_ok=True, parents=True)
    if (a.out / "learned.json").exists() or (
        a.tensors and any(a.out.glob("batch-*.pt"))
    ):
        p.error("choose a fresh directory")
    config = EngineArgs(
        model=str(a.target.resolve()),
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=3,
        block_size=16,
        kv_cache_memory_bytes=96 * 2**20,
        dtype="bfloat16",
        seed=17,
        gpu_memory_utilization=0.55,
        enable_prefix_caching=False,
        disable_log_stats=True,
        enforce_eager=True,
        async_scheduling=False,
        speculative_config=dict(
            method="draft_model",
            model=str(a.draft.resolve()),
            num_speculative_tokens=2,
            draft_sample_method="probabilistic",
            rejection_sample_method="standard",
        ),
    )
    engine = LLMEngine.from_engine_args(config)
    try:
        pair = Pair(engine)
        pair.archive = a.out if a.tensors else None
        data = pair.run()
        with (a.out / "learned.json").open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
