"""vLLM 0.11.2. Run the five Mamba-2 functions, with real varlen metadata, on a CUDA device."""

import json
import sys
from itertools import accumulate

import torch
import vllm
from vllm.model_executor.layers.mamba.ops.ssd_combined import mamba_chunk_scan_combined_varlen
from vllm.v1.attention.backends.mamba2_attn import compute_varlen_chunk_metadata

from device import device, measure, pair, relative

H, P, N, G = 8, 64, 64, 2


def inputs(lengths):
    gen = torch.Generator().manual_seed(290)
    t = sum(lengths)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).cuda()

    x = rand(t, H, P).bfloat16()
    dt = (rand(t, H) * 0.15 - 2.0).float()
    a = -torch.linspace(0.25, 1, H, device="cuda")
    b, c = [(rand(t, G, N) * 0.125).bfloat16() for _ in range(2)]
    ini = rand(len(lengths), H, P, N) * 0.01
    return x, dt, a, b, c, ini


def reference(data, lengths):
    # Apply a positive step once. Input u_t is dt_t * x_t.
    x, dt, a, b, c, ini = [p.cpu().double() for p in data]
    dt = torch.nn.functional.softplus(dt)
    b, c = [p.repeat_interleave(H // G, dim=1) for p in (b, c)]
    ys, final = [], []
    first = 0
    for n, h in zip(lengths, ini):
        for i in range(first, first + n):
            h = (a * dt[i]).exp()[:, None, None] * h + (dt[i, :, None] * x[i])[:, :, None] * b[
                i, :, None, :
            ]
            ys.append((c[i, :, None, :] * h).sum(-1))
        final.append(h)
        first += n
    return torch.stack(ys).cuda(), torch.stack(final).cuda()


def program(data, lengths, m, storage=torch.float32, layout=None):
    assert min(lengths) > 0 and sum(lengths) == len(data[0])
    qsl = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
    bounds, last, ids = compute_varlen_chunk_metadata(qsl, m) if layout is None else layout
    assert torch.all(last >= 0)
    assert torch.equal(bounds[last + 1], qsl[1:])
    meta = [v.cuda() for v in (qsl, bounds, last, ids)]
    x, dt, a, b, c, ini = data
    # The output kernel selects a pointer to either a cached initial or a previous block.
    ini = ini.to(storage)
    out = torch.empty_like(x)

    def call(all_states=False):
        s = mamba_chunk_scan_combined_varlen(
            x,
            dt,
            a,
            b,
            c,
            m,
            *meta,
            out,
            initial_states=ini,
            dt_softplus=True,
            state_dtype=storage,
            return_intermediate_states=all_states,
        )
        return out, s

    return call, [v.tolist() for v in (bounds, last, ids)]


def after(data, state):
    # Same additional row independently for every request.
    x, dt, a, b, c, _ = [p.double() for p in data]
    dt = torch.nn.functional.softplus(dt)
    old = state.double() * (a * dt).exp()[:, :, None, None]
    h = old + (dt[:, :, None] * x)[:, :, :, None] * b.repeat_interleave(H // G, 1)[:, :, None, :]
    return (h * c.repeat_interleave(H // G, 1)[:, :, None, :]).sum(-1)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    record = {"device": device(2300), "vllm": vllm.__version__}
    empty = torch.tensor([0, 65, 65, 96], dtype=torch.int32)
    record["with_empty"] = [v.tolist() for v in compute_varlen_chunk_metadata(empty, 64)]
    same_rows = {}
    for lengths in ([65, 31, 129], [4096], [65] * 63 + [1]):
        data = inputs(lengths)
        ref = reference(data, lengths)
        more = inputs([1] * len(lengths))
        cases, info = {}, {}
        for m in (64, 128):
            f, (edges, last, ids) = program(data, lengths, m)
            out, s = f()
            # Both modes reuse the same output buffer.
            result = out.clone(), s.clone()
            second, exits = f(True)
            torch.testing.assert_close(result[0], second, atol=0, rtol=0)
            torch.testing.assert_close(result[1], exits[last], atol=0, rtol=0)
            s = result[1]
            errors = pair(result, ref)
            extra = relative(after(more, s), after(more, ref[1]))
            key = str(m)
            info[key] = dict(
                errors=errors, extra=extra, blocks=len(ids), square=len(ids) * m * m, modes_equal=True
            )
            if len(lengths) == 3:
                info[key].update(edges=edges, last=last, ids=ids)
                bf, _ = program(data, lengths, m, torch.bfloat16)
                info[key]["bf16_errors"] = pair(bf(), ref)
                changed = list(data)
                changed[-1] = changed[-1].clone()
                changed[-1][0] += 1
                changed_run, _ = program(changed, lengths, m)
                y2, s2 = changed_run()
                assert torch.equal(y2[65:], result[0][65:]) and torch.equal(s2[1:], s[1:])
                assert not torch.equal(y2[:65], result[0][:65])
                info[key]["other_sequences_unchanged"] = True
            cases[key] = f
            print("verified", len(lengths), m, len(ids), errors, file=sys.stderr)
        record[str(len(lengths))] = dict(lengths=lengths, checks=info)
        if sum(lengths) == 4096:
            same_rows.update({f"{len(lengths)}x{key}": f for key, f in cases.items()})
        else:
            record[str(len(lengths))]["times"] = measure(cases, repeat=8)
    record["4096rows"] = {"times": measure(same_rows, repeat=8)}
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
