"""Change the chunk boundary of B in isolation. No serving times are measured."""
from device import (torch, os, Path, PROMPT, Tokenizer, Qwen3ForCausalLM, append,
                    Store, distance, save, sample, REV)


@torch.inference_mode()
def main():
    root = Path(os.environ["Q3"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tok.encode(PROMPT["B"]).ids
    assert len(ids) == 17
    net = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16,
                                           attn_implementation="sdpa").eval().cuda()
    work = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    inputs = torch.tensor([ids], device="cuda")

    def hf(split):
        past = None
        if split:
            past = net(inputs[:, :split], use_cache=True).past_key_values
        return net(inputs[:, split:], past_key_values=past, use_cache=True).logits[0]

    def paged(split, direct):
        state = Store(net, [0, 1])
        state.pool.open("B")
        if split:
            append(net, state, work, ["B"], [ids[:split]], direct=direct, projection="none")
        return append(net, state, work, ["B"], [ids], direct=direct, projection="all")

    output = {}
    for cut in (0, 14):
        output["transformers"+str(cut)] = hf(cut)[-3:]
        output["gather"+str(cut)] = paged(cut, False)[-3:]
        output["direct"+str(cut)] = paged(cut, True)[-3:]
    res = dict(revision=REV, ids=ids, distributions={}, pairs={})
    for name, x in output.items():
        assert torch.isfinite(x).all()
        picked, short, p, cuts = sample(x[-1:], torch.tensor([0.55], device="cuda"))
        res["distributions"][name] = dict(ids=short[0].tolist(), p=p[0].tolist(),
                                           cuts=cuts[0].tolist(), hypothetical=picked.item())
        for ref, y in output.items():
            if ref < name:
                res["pairs"][ref+"-"+name] = [distance(a, b) for a, b in zip(y, x, strict=True)]
    save("split", res)


if __name__ == "__main__":
    main()
