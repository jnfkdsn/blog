"""Run one pinned version at a time. Same weights, CPU and two-row continuation."""
import argparse
from pathlib import Path

import torch
import transformers
from transformers.models.qwen3_5 import modeling_qwen3_5 as impl

from backbone import IDS, inputs, diff, tv, show


def report(label, ref, x):
    print(label, "max", f"{diff(ref, x):.7g}", "TV", [f"{d:.6g}" for d in tv(ref,x)],
          "top", x.argmax(-1).tolist())


def snapshots(cache):
    first = cache.layers[0]
    return (first.conv_states.clone(), first.recurrent_states.clone(),
            cache.layers[3].keys.clone(), cache.layers[3].values.clone())


@torch.inference_mode()
def run(folder, trace=None):
    torch.set_num_threads(4)
    print("torch", torch.__version__, "transformers", transformers.__version__)
    tokenizer = inputs(folder)
    if impl.causal_conv1d_fn or impl.chunk_gated_delta_rule or impl.FusedRMSNormGated:
        raise RuntimeError("This comparison requires the PyTorch fallback; see README.")
    model, info = impl.Qwen3_5ForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("mismatched_keys"), info
    model.eval()
    assert model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    first = model.model.layers[0].linear_attn
    assert first.recurrent_gated_delta_rule is impl.torch_recurrent_gated_delta_rule
    assert first.chunk_gated_delta_rule is impl.torch_chunk_gated_delta_rule
    rows = {}
    def capture(i):
        def hook(module, args, result):
            rows[i] = result[0].clone() if isinstance(result, torch.Tensor) else result[0][0].clone()
        return hook
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(capture(i))

    def call(ids, saved=None):
        result = model(input_ids=torch.tensor([ids]), use_cache=True, past_key_values=saved)
        return result.logits[0], result.past_key_values

    y, complete = call(IDS)
    ref = snapshots(complete)
    path = dict(rows)
    print("whole", show(tokenizer, y[-1]))
    print("conv, matrix, key, value at T=10", [(list(t.shape), str(t.dtype)) for t in ref])
    forced = [103735]  # 杭州
    expected, _ = call(IDS + forced)
    for sizes in ((1, 1), (2,)):
        _, cached = call(IDS[:8])
        out, hidden = [], []
        pos = 8
        for n in sizes:
            part, cached = call(IDS[pos:pos+n], cached)
            pos += n
            out.append(part)
            hidden.append(rows[0])
        out = torch.cat(out)
        report(str(sizes), y[8:], out)
        print("block0 max", f"{diff(path[0][8:], torch.cat(hidden)):.7g}", "state max",
              [f"{diff(x,z):.7g}" for x,z in zip(ref, snapshots(cached))])
        if trace and sizes == (2,):
            torch.save({"logits": y, "layers": path, "state": ref, "append": out,
                        "appended0": torch.cat(hidden)}, trace)
        z, _ = call(forced, cached)
        report("same next input " + str(forced), expected[-1:], z)
        if sizes == (1, 1) or transformers.__version__ == "5.8.1":
            assert max(tv(y[8:], out)) < .001 and tv(expected[-1], z[-1]) < .001

    # Cross an internal 64-row boundary without invoking any cached multi-row branch.
    long_ids = IDS[:8] * 8 + IDS[:3]
    all_rows, full = call(long_ids)
    matrix = full.layers[0].recurrent_states.clone()
    _, parts = call(long_ids[:63])
    outputs = []
    for token in long_ids[63:]:
        step, parts = call([token], parts)
        outputs.append(step)
    split = torch.cat(outputs)
    report("67 vs 63+1+1+1+1 at positions 63..66", all_rows[63:], split)
    print("block0 matrix at 67", diff(matrix, parts.layers[0].recurrent_states))
    assert max(tv(all_rows[63:],split)) < .001


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--trace", type=Path, help="optional local trace, do not distribute")
    args = parser.parse_args()
    run(args.model, args.trace)
