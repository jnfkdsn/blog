"""Compile the chapter 7 contract. Compare both turns on an independent physical permutation."""
import os
from pathlib import Path
import sys

import torch
from probe import lower, save, trace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"capture"))
from qwen import collect, coordinates, first, Qwen3ForCausalLM, Tokenizer
from effects import attention
from observe import compare


def physical(t, samples, perm):
    _, _, (page, offset), q, kv, _ = samples
    loc, valid = coordinates(t)
    loc[..., 0] = perm[loc[..., 0]]
    return perm[page], offset, kv, q, loc, valid


@torch.no_grad()
def main():
    if torch.cuda.mem_get_info()[0] < 5 << 30:
        raise RuntimeError("allow 5 GiB free GPU memory")
    folder = Path(os.environ["Q3"])
    net = Qwen3ForCausalLM.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16,
                                          attn_implementation="sdpa").eval().cuda()
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    _, rows, _, schedule = collect(net, tok)
    del net
    parts, results = [], []
    fn = torch.compile(attention, fullgraph=True, dynamic=False,
                       backend=lambda gm, args: lower(gm, args, "update", parts))
    turns = schedule["turns"]
    assert [t["names"] for t in turns] == ["AB", "CA"]
    for order in [[0, 1, 2], [1, 2, 0]]:
        perm = torch.tensor(order, device="cuda")
        a, b = [physical(t, v, perm) for t, v in zip(turns, rows, strict=True)]
        # pool[perm[old_page]] contains the corresponding logical page.
        initial = rows[0][0][perm.argsort()]
        pool, reference = initial.clone(), initial.clone()
        saved = pool.transpose(1, 2)
        for i, task in enumerate((a,b)):
            eager = attention(reference, *task)
            got = fn(pool, *task)
            assert torch.equal(got, eager)
            torch.testing.assert_close(pool[perm], rows[i][1], rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(saved, reference.transpose(1,2), rtol=0, atol=0, equal_nan=True)
            results.append(dict(order=order, names=turns[i]["names"], trace=compare(got,eager),
                                snapshot=True, alias=True, deliveries=len(parts)))
        # One more test with the same second-round Q, K, V. Replace unused NaN by zero.
        stale = torch.nan_to_num(initial)
        fresh = stale.clone()
        first_out = fn(fresh, *a)
        again = fn(stale.clone(), *a)
        assert torch.equal(first_out, again)
        good = fn(fresh, *b)
        bad = fn(stale, *b)
        assert torch.equal(good, got)
        delta = [compare(x,y) for x,y in zip(good,bad,strict=True)]
        assert [v["changed"]>0 for v in delta] == [False,False,False,True]
        # Only profile a correct path on a separate reset copy.
        tmp = initial.clone()
        y, kernels = trace("update"+str(order[0]),lambda:fn(tmp, *a))
        assert torch.equal(y, first_out)
        results[-1].update(discard=delta, first_kernels=kernels)
        print(order, "bad second", delta, "launches",len(kernels))
    assert len(parts)==1
    save("update", dict(model=first.REV, turns=turns, parts=parts, results=results))


if __name__ == "__main__":
    main()
