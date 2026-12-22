"""Chapters 25–27. Qwen3.5 text backbone. All files local, no custom code.
One sequence, no padding. See README for exact versions, prompts and limits.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as impl

from boundaries import meet

TEXT = ("以下是周一的会议记录。上午九点，三位编辑在一楼讨论新书目录，"
        "中午一起去楼下吃饭。下午两点，负责印刷的同事送来样书。"
        "大家核对了所有的插图、公式与页码，把改动写在最后一页。"
        "下午五点，编辑给作者发了邮件，请他确认下一版的封面颜色。"
        "周二上午，作者回复了邮件，建议保留原来的蓝色。")
CASES = [(who, a, b) for a, b in [('杭州', '苏州'), ('苏州', '杭州'),
                                  ('北京', '上海'), ('上海', '北京')] for who in '甲乙']
FIELDS = ('conv_states', 'recurrent_states', 'keys', 'values')


def pack(cache):
    # Explicit tensor copies. Keep only the four fields needed by this backend.
    return [{k: x.contiguous().clone() for k in FIELDS if
             (x := getattr(layer, k, None)) is not None} for layer in cache.layers]


def restore(config, rows):
    cache = impl.DynamicCache(config=config)
    for i, row in enumerate(rows):
        if 'keys' in row:
            cache.update(row['keys'].clone(), row['values'].clone(), i)
        else:
            cache.update_conv_state(row['conv_states'], i)
            cache.update_recurrent_state(row['recurrent_states'], i)
    return cache


def size(rows):
    return {k: sum(d[k].nbytes for d in rows if k in d) for k in FIELDS}


def tv(y, z):
    return float((y.float().softmax(-1) - z.float().softmax(-1)).abs().sum() / 2)


def clock(device):
    if device == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter_ns()


def timed(f, device, repeats):
    # One warmup. The returned object stays alive until the device is synchronized.
    f()
    result = []
    for _ in range(repeats):
        start = clock(device)
        out = f()
        result.append((clock(device) - start) / 1e6)
        del out
    return result


class Runner:
    def __init__(self, path, device):
        self.device = device
        self.tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
        self.net, info = impl.Qwen3_5ForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='eager',
            output_loading_info=True)
        assert not info.get('missing_keys') and not info.get('mismatched_keys'), info
        self.net.eval().to(device)
        self.config = self.net.model.config
        assert self.config.layer_types == (['linear_attention'] * 3 + ['full_attention']) * 6
        mixer = self.net.model.layers[0].linear_attn
        assert mixer.chunk_gated_delta_rule is impl.torch_chunk_gated_delta_rule
        assert mixer.recurrent_gated_delta_rule is impl.torch_recurrent_gated_delta_rule
        self.ids = self.encode(TEXT)
        assert self.ids.shape[1] >= 80

    def encode(self, text):
        return torch.tensor([self.tokenizer.encode(text, add_special_tokens=False).ids],
                            device=self.device)

    def __call__(self, ids, cache=None):
        out = self.net(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
        return out.logits[0, -1], out.past_key_values

    def traced(self, ids, cache):
        blocks = []
        hooks = [block.register_forward_hook(lambda m, args, y: blocks.append(y.clone()))
                 for block in self.net.model.layers]
        try:
            logits, cache = self(ids, cache)
        finally:
            for hook in hooks:
                hook.remove()
        return logits, cache, torch.cat(blocks)


def compare(r):
    # Record one continuous path. No state from a restored run enters this path.
    memory, ref, start, cache = {}, {}, 0, None
    for end in (32, 33, 34, 35, 64, 65, 66, 67, 68):
        y, cache, blocks = r.traced(r.ids[:, start:end], cache)
        assert cache.get_seq_length() == end
        ref[end] = y, blocks
        if end in (32, 64, 65, 68):
            memory[end] = pack(cache)
        start = end
    rec = {'input': r.ids[0, :68].tolist(), 'checks': []}
    rec['layout'] = {k: [list(x.shape), str(x.dtype)]
                     for d in memory[64][:4] for k, x in d.items()}
    for t in (32, 64, 65):
        for field in ('clean', 'matrix', 'conv', 'tail'):
            c = restore(r.config, memory[t])
            assert c.get_seq_length() == t
            if field == 'matrix':
                c.layers[0].recurrent_states.zero_()
            if field == 'conv':
                c.layers[0].conv_states.zero_()
            if field == 'tail':
                # Zero the last logical 16-row page, keeping all shapes and positions.
                begin = (t - 1) // 16 * 16
                for x in (c.layers[3].keys, c.layers[3].values):
                    x[:, :, begin:t, :].zero_()
            probes = []
            for i in range(t, t + 3):
                z, c, layers = r.traced(r.ids[:, i:i+1], c)
                y, expected = ref[i + 1]
                delta = (layers - expected).float().abs().amax((1, 2))
                changed = delta.nonzero().flatten().tolist()
                probes.append(dict(input_row=i + 1, first_block=changed[0] if changed else None,
                                   block_max=delta.tolist(), tv=tv(y, z),
                                   top=[int(y.argmax()), int(z.argmax())]))
                if field == 'clean':
                    assert not changed and torch.equal(y, z)
            rec['checks'].append(dict(t=t, payload=size(memory[t]), variant=field, probes=probes))
    # A full native 64-row chunk in one call, then one-token calls.
    # A pause in the middle of a Python call is never assumed.
    _, whole_cache = r(r.ids[:, :64])
    native = pack(whole_cache)
    fresh = restore(r.config, native)
    native_checks = []
    for i in range(64, 67):
        x = r.ids[:, i:i+1]
        base, whole_cache, a = r.traced(x, whole_cache)
        copied, fresh, b = r.traced(x, fresh)
        assert torch.equal(base, copied) and torch.equal(a, b)
        native_checks.append(tv(base, ref[i + 1][0]))
    rec['native'] = dict(restored_equal=True, tv_vs_partition=native_checks)
    # Chapter 26: thin the available checkpoints while keeping the input unchanged.
    # KV through 64 (aligned to logical pages). For the linear groups, only
    # the first group still has a copy at 64. A later state at 65 cannot help.
    kv = memory[64]
    early = {i: memory[i][:3] for i in (32, 64)}
    late = {i: memory[i][4:] for i in (32, 65)}
    start_at, trace = meet([set(range(0, 65, 16)), {0, *early}, {0, *late}], 64)
    assert start_at == 32
    selected = []
    for j in range(24):
        if j % 4 == 3:
            selected.append({k: x[:, :, :start_at] for k, x in kv[j].items()})
        else:
            selected.append(early[start_at][j] if j < 3 else late[start_at][j-4])
    c = restore(r.config, selected)
    assert c.get_seq_length() == start_at
    for start, end in ((start_at, 33), (33, 34), (34, 35), (35, 64)):
        _, c = r(r.ids[:, start:end], c)
    at64 = pack(c)
    assert all(torch.equal(d[k], other[k]) for d, other in zip(at64, memory[64]) for k in d)
    z, _ = r(r.ids[:, 64:65], c)
    assert torch.equal(z, ref[65][0])
    # Changing the row grouping is a separate comparison.
    single, _ = r(r.ids[:, :65])
    block, _ = r(r.ids[:, 32:65], restore(r.config, memory[32]))
    rec['replay'] = dict(common=start_at, rounds=trace, equal_state_at_64=True, equal_logits_at_65=True,
                         whole_tv=tv(single, z), packed_suffix_tv=tv(block, z))
    return rec


def costs(r, repeats):
    # One row of the cost table per possible starting state (0 is free).
    # Costs include rebuilding a writable private copy and projecting one last row
    # for each nonempty replay. Inputs and parameters are already on device.
    points = (0, 16, 32, 48, 64, 80)
    rows = {}
    for start in points:
        data = rows[start] = {'to': {}}
        if start:
            _, cache = r(r.ids[:, :start])
            saved = pack(cache)
            data['save'] = timed(lambda: pack(cache), r.device, repeats)
            data['bytes'] = size(saved)
        for end in points:
            if start > end or end == 0:
                continue

            def recover():
                c = restore(r.config, saved) if start else None
                if end > start:
                    return r(r.ids[:, start:end], c)
                return c

            data['to'][end] = timed(recover, r.device, repeats)
    return rows


def anchor_trial(r, who, a, b, repeats, copies, colon, control=False):
    # Raw completion, no chat template. Both answers must be single tokens.
    if not colon:
        a, b = (s.replace('北京', '南京') for s in (a, b))
    pre = f'甲住在{a}。乙住在{b}。' + TEXT * copies
    prompt = f'根据最开头的记录，{who}' + ('居住的城市是：' if colon else '住在')
    gold = a if who == '甲' else b
    ids, query, answer = map(r.encode, (pre, prompt, gold))
    assert answer.numel() == 1
    assert torch.equal(r.encode(pre + prompt + gold), torch.cat([ids, query, answer], dim=1))
    entries = list(range(0, 24, 4))
    layers = r.net.model.layers
    starts = []
    hooks = [layers[i].register_forward_pre_hook(lambda m, args: starts.append(args[0].clone()))
             for i in entries]
    try:
        _, original = r(ids)
    finally:
        for h in hooks:
            h.remove()
    assert len(starts) == 6
    truth = pack(original)

    def read(c):
        # The first score is measured at the same query, then one forced input.
        first, c = r(query, c)
        second, _ = r(answer, c)
        return first, second

    ref, forced = read(restore(r.config, truth))
    record = dict(question=who, cities=[a, b], target=gold, rows=ids.shape[1],
                  query_ids=query[0].tolist(), target_id=answer.item(), trials=[])
    def execute(c, anchors):
        # Execute three complete blocks per group. No full attention or
        # cross-group forwarding. Each layer updates its own cached state.
        for i, h in zip(entries, anchors):
            for j in range(i, i + 3):
                h = layers[j](h, position_embeddings=None, past_key_values=c, use_cache=True)
        return c

    def inspect(c):
        for i in entries:
            kv = truth[i + 3]
            c.update(kv['keys'].clone(), kv['values'].clone(), i + 3)
        sq_error, sq_truth = 0., 0.
        short_error = []
        for d, layer in zip(truth, c.layers):
            if 'recurrent_states' in d:
                target = d['recurrent_states'].float()
                sq_error += float((target - layer.recurrent_states.float()).square().sum())
                sq_truth += float(target.square().sum())
                short_error.append(float((d['conv_states'] - layer.conv_states).abs().max()))
        got, after = read(c)
        top = int(got.argmax())
        metrics = dict(matrix_relative=(sq_error / sq_truth)**.5, conv_max=max(short_error),
                       tv=tv(ref, got), forced_tv=tv(forced, after), greedy_id=top,
                       greedy=r.tokenizer.decode([top], skip_special_tokens=False),
                       correct=top == answer.item())
        return metrics, got

    def empty():
        return impl.DynamicCache(config=r.config)

    if control:
        # Split in the same place and keep the cached continuation branch,
        # including when resetting all 18 layers' states to zero.
        assert ids.shape[1] == 408
        prefix = [x[:, :344].clone() for x in starts]
        suffix = [x[:, 344:].clone() for x in starts]
        full, scores = inspect(execute(empty(), starts))
        assert full['matrix_relative'] == full['conv_max'] == 0 and torch.equal(scores, ref)
        record['trials'].append(dict(mode='whole', **full))
        for mode in ['keep', 'matrix', 'conv', 'both', 'fresh']:
            c = empty()
            if mode != 'fresh':
                execute(c, prefix)
                for i in entries:
                    for j in range(i, i + 3):
                        if mode in ('matrix', 'both'):
                            c.layers[j].recurrent_states.zero_()
                        if mode in ('conv', 'both'):
                            c.layers[j].conv_states.zero_()
                        assert c.has_previous_state(j)
            stats, y = inspect(execute(c, suffix))
            if mode == 'keep':
                intact = y
            record['trials'].append(dict(mode=mode, tv_vs_keep=tv(intact, y), **stats))
        return record

    for length in ([4, 16, 64] + ([256] if copies > 1 else []) + [ids.shape[1]]):
        anchors = [x[:, -length:].clone() for x in starts]
        times = timed(lambda: execute(empty(), anchors), r.device, repeats) if repeats else []
        stats, got = inspect(execute(empty(), anchors))
        if length == ids.shape[1]:
            assert stats['matrix_relative'] == stats['conv_max'] == 0 and torch.equal(got, ref)
        record['trials'].append(dict(length=length, bytes=sum(x.nbytes for x in anchors),
                                     group_ms=times, **stats))
    return record


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cpu')
    parser.add_argument('--run', choices=['compare', 'costs', 'anchors', 'colon', 'control'], default='compare')
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    assert args.repeats > 0 and transformers.__version__ == '5.8.1'
    assert not (impl.causal_conv1d_fn or impl.chunk_gated_delta_rule or impl.FusedRMSNormGated)
    torch.set_num_threads(6)
    r = Runner(args.model, args.device)
    record = dict(torch=torch.__version__, transformers=transformers.__version__,
                  device=torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
                  hidden=r.config.hidden_size, dtype='bfloat16', experiment=args.run)
    if args.run == 'compare':
        result = compare(r)
    elif args.run == 'costs':
        result = costs(r, args.repeats)
    elif args.run == 'control':
        result = anchor_trial(r, *CASES[0], repeats=0, copies=5, colon=False, control=True)
    else:
        result = [anchor_trial(r, *case, args.repeats if i == 0 else 0, copies, args.run == 'colon')
                  for copies in (1, 5) for i, case in enumerate(CASES)]
    print(json.dumps(dict(record, result=result), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
