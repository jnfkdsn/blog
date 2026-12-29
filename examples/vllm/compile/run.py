"""Recompile the backbone or reuse it. Use a fresh local directory and your own weights."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parents[1]
MODES = ("cold", "warm", "wide", "copy", "foreign", "exact", "small", "cut", "overload", "strict64", "strict128", "on", "heads", "cross-on",
         "cross-heads", "bad", "trace", "trace-on", "trace-exact", "trace-heads")


def environment(cache):
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_DO_NOT_TRACK="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1", VLLM_HOST_IP="127.0.0.1", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1",
        VLLM_CACHE_ROOT=str(cache / "vllm"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )


def options(model, group):
    pre = [1, 2, 4, 8, 16, 32, 64, 128, 192]
    if group == "wide":
        pre.remove(64)
    if group == "small":
        pre = pre[:6]
    if group == "exact":
        pre.insert(6, 33)
    return dict(
        model=str(model), max_model_len=192, max_num_batched_tokens=192, max_num_seqs=4,
        block_size=16, kv_cache_memory_bytes=96 * 1024**2, gpu_memory_utilization=0.52,
        seed=17, dtype="bfloat16", async_scheduling=False, enable_prefix_caching=True,
        skip_tokenizer_init=True, disable_log_stats=True, enable_chunked_prefill=True,
        compilation_config=dict(
            backend="inductor", compile_sizes=[], custom_ops=["none", "+rotary_embedding"],
            pass_config=dict(enable_qk_norm_rope_fusion=group in ("on", "heads")),
            cudagraph_mode="FULL_AND_PIECEWISE", prefill_cudagraph_capture_token_sizes=pre,
            decode_cudagraph_capture_request_sizes=[1, 2, 4], cudagraph_num_of_warmups=1,
        ),
    )


def add(engine, uid, ids, count=1):
    from vllm import SamplingParams
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    msg = parse_model_prompt(engine.vllm_config.model_config, dict(prompt_token_ids=ids))
    (prompt,) = engine.renderer.render_cmpl([msg], engine.renderer.default_cmpl_tok_params)
    engine.add_request(uid, prompt, SamplingParams(
        temperature=0, ignore_eos=True, detokenize=False, max_tokens=count
    ))


def main(before_build=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("model", type=Path)
    parser.add_argument("--root", type=Path, default=BASE / "runs/compile")
    a = parser.parse_args()
    tag, root = a.mode, a.root.resolve()
    group = {"warm": "cold", "strict64": "cold", "strict128": "wide", "copy": "cold", "foreign": "cold", "cross-on": "on", "cross-heads": "heads",
             "trace": "cold", "trace-on":"on", "trace-heads": "heads", "trace-exact": "exact"}.get(tag, tag)
    cache = root / "cache" / group
    if group == tag:
        cache.mkdir(exist_ok=False, parents=True)
    elif not (cache / "vllm/torch_compile_cache/torch_aot_compile").is_dir():
        parser.error(f"run {group} first in this directory")
    out = root / tag
    out.mkdir(exist_ok=False, parents=True)
    environment(cache)
    import torch
    import vllm
    from vllm import EngineArgs, LLMEngine
    from vllm.compilation.counter import compilation_counter as cc

    assert vllm.__version__ == "0.36.0" and torch.cuda.is_available()
    assert (a.model / "config.json").is_file()
    p = json.loads((BASE / "entry/prompts.json").read_text())
    if tag.startswith("strict"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    conf = options(a.model.resolve(), group)
    data = dict(mode=tag, vllm=vllm.__version__, torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                steps=[], requested=conf["compilation_config"])
    if tag == group:
        from compiler import instrument
        instrument(tag, out, data, conf)
    if before_build is not None:
        before_build()
    start = time.perf_counter()
    try:
        engine = LLMEngine.from_engine_args(EngineArgs(**conf))
    except Exception as ex:
        if tag != "bad":
            raise
        from compiler import diagnose
        data["errors"] = diagnose(ex)
        (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
        return
    try:
        assert tag != "bad", "the intentionally invalid compiler setting did not fail"
        core = engine.engine_core.engine_core
        runner = core.model_executor.driver_worker.model_runner
        cfg = engine.vllm_config.compilation_config
        data.update(startup_s=round(time.perf_counter() - start, 4),
                    counters=asdict(cc), graph=cfg.cudagraph_mode.name,
                    guards=cfg.dynamic_shapes_config.evaluate_guards,
                    split=cfg.splitting_ops, ops=cfg.custom_ops,
                    inductor_partition=cfg.use_inductor_graph_partition,
                    breakable=cfg.use_breakable_cudagraph, runner=type(runner).__module__)
        if tag.startswith("strict"):
            data["allow_bf16_reduced_precision_reduction"] = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            assert not data["allow_bf16_reduced_precision_reduction"] and cc.num_aot_artifacts_loaded == 1
        assert cfg.uses_rope_kernel() and not data["breakable"] and not data["inductor_partition"]
        if tag.startswith("trace"):
            from measure import profile
            profile(engine, p, tag, out)
        else:
            obs = Observe(runner, root, tag)
            for key, requests in [
                ("pair", [("A", p["A"], 2), ("B", p["B"], 1)]),
                ("one", [("D", p["D"], 2)]),
                ("next", [("append", p["A"] + [6602], 1)]),
            ]:
                for uid, ids, count in requests:
                    add(engine, uid, ids, count)
                for i in range(max(item[2] for item in requests)):
                    obs.row = {"name": key + str(i), "replays": 0}
                    results = engine.step()
                    obs.row["answers"] = {item.request_id: [item.num_cached_tokens,
                        list(item.outputs[0].token_ids), item.finished] for item in results}
                    data["steps"].append(obs.row)
                    print("STEP", obs.row["name"], obs.row["desc"], obs.row["answers"])
            assert data["steps"][-1]["answers"]["append"][0] == 16
            data["final"] = asdict(cc)
            data["backend"] = type(obs.layers[0].impl).__name__
            (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
        print("DONE", tag, data["counters"])
    finally:
        engine.engine_core.shutdown()


class Observe:
    """Synchronous snapshots, never installed during timing or graph capture."""

    def __init__(self, runner, root, tag):
        import torch
        self.root, self.tag = root, tag
        self.buffers = {}
        self.layers = [layer.self_attn.attn for layer in runner.get_model().model.layers]
        assert len(self.layers) == 28
        replay = torch.cuda.CUDAGraph.replay

        def submit(graph):
            result = replay(graph)
            self.row["replays"] += 1
            return result

        torch.cuda.CUDAGraph.replay = submit

        def watch(obj, key, func):
            call = getattr(obj, key)
            setattr(obj, key, lambda *a, **kw: func(call, *a, **kw))

        watch(runner, "gather_batch_req_state", self.phase)
        watch(runner, "prepare_inputs", self.inputs)
        watch(runner, "prepare_attn", self.layout)
        watch(runner.model_state, "compute_sample_logits", self.logits)

    def phase(self, call, *a, **kw):
        state, uniform = call(*a, **kw)
        self.row.update(eligible=bool(state.decode_graph_eligible), uniform=uniform,
                        prefill=state.is_prefilling_np.tolist())
        return state, uniform

    def inputs(self, call, decision, state, desc, *a, **kw):
        result = call(decision, state, desc, *a, **kw)
        self.row.update(desc=[desc.cg_mode.name, desc.num_tokens, desc.num_reqs,
                              desc.uniform_token_count, desc.num_active_loras, desc.num_ubatches])
        return result

    def layout(self, call, batch):
        import torch
        tables, slots = call(batch)
        n, r = batch.num_tokens, batch.num_reqs
        lengths = batch.seq_lens[:r].tolist()
        pages = [tables[0][i, :(k + 15) // 16].tolist() for i, k in enumerate(lengths)]
        handles = {}
        for key, tensor in dict(ids=batch.input_ids, positions=batch.positions, seq=batch.seq_lens,
                                tables=tables[0], writes=slots, pool=self.layers[0].kv_cache).items():
            handles[key] = self.buffers.setdefault(tensor.data_ptr(), len(self.buffers))
        self.row.update(valid=n, ids=batch.input_ids[:n].tolist(), pos=batch.positions[:n].tolist(),
                        starts=batch.query_start_loc_np[:r+1].tolist(), pages=pages, lengths=lengths,
                        writes=slots[0, :batch.num_tokens_after_padding].tolist(),
                        take=batch.logits_indices.tolist(), buffers=handles)
        if self.row["name"] in ("pair0", "next0"):
            self.page = pages[0][0]
            if self.tag in ("copy", "foreign"):
                if self.row["name"] == "pair0":
                    assert batch.query_start_loc_np[1] == 16
                    self.source = pages[int(self.tag == "foreign")][0]
                else:
                    assert self.row["pos"] == [16] and self.row["ids"] == [6602]
                    # Local fault injection using only our two synthetic requests.
                    for layer, values in zip(self.layers, self.saved, strict=True):
                        layer.kv_cache[self.page].copy_(values)
                    self.row["injected"] = self.source
            if self.row["name"] == "next0" and self.tag.startswith("cross-"):
                origin = "on" if self.tag == "cross-heads" else "heads"
                shape = (28, 8, 16, 256)
                src = self.root / origin / "history.bf16"
                assert src.stat().st_size == 2 * torch.Size(shape).numel()
                history = torch.from_file(str(src), size=torch.Size(shape).numel(),
                                          dtype=torch.bfloat16).reshape(shape).cuda()
                assert self.row["pos"] == [16] and pages[0][1] != self.page
                for layer, values in zip(self.layers, history, strict=True):
                    layer.kv_cache[self.page].copy_(values)
                self.row["injected"] = origin
        return tables, slots

    def logits(self, call, hidden):
        import torch
        z = call(hidden)
        name = self.row["name"]
        assert z.dtype == torch.bfloat16 and z.shape[-1] == 151936 and torch.isfinite(z).all()
        self.row.update(top=z.argmax(-1).tolist(), shape=list(z.shape))
        self.save(z, name)
        if name in ("pair0", "next0"):
            if name == "pair0" and self.tag in ("copy", "foreign"):
                self.saved = torch.stack([layer.kv_cache[self.source] for layer in self.layers])
                self.save(self.saved, "saved")
            t = torch.stack([layer.kv_cache[self.page] for layer in self.layers])
            assert list(t.shape) == [28, 8, 16, 256] and torch.isfinite(t).all(), t.shape
            self.save(t, "history" if name == "pair0" else "after")
        return z

    def save(self, x, name):
        import torch
        x.detach().contiguous().view(torch.int16).cpu().numpy().tofile(
            self.root / self.tag / (name + ".bf16"))


if __name__ == "__main__":
    main()
