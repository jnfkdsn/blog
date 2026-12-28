"""Localize a prefix discrepancy. Compare the same logical row under six executions."""
from device import (torch, os, Path, PROMPT, Tokenizer, Qwen3ForCausalLM, append,
                    Store, save, REV, json)


@torch.inference_mode()
def main():
    root = Path(os.environ["Q3"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    run = json.loads((Path(__file__).resolve().parents[1] / "results/model.json").read_text())
    ids = run["schedule"]["turns"][1]["inputs"]["A"]
    assert ids[:15] == tok.encode(PROMPT["A"]).ids
    net = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16,
                                           attn_implementation="sdpa").eval().cuda()
    work = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    x = torch.tensor([ids], device="cuda")
    states = {}
    for n in (15, 17):
        cache = net(x[:, :n], use_cache=True, logits_to_keep=1).past_key_values
        states["native"+str(n)] = torch.stack([torch.stack((k[0], v[0]), dim=0)
                                               for k, v in cache]).transpose(2, 3)[:, :, :15]
        for route in ("gather", "direct"):
            # Same physical row as the initial A in device.py.
            store = Store(net, [2, 0, 1])
            store.pool.open("A")
            append(net, store, work, ["A"], [ids[:n]], direct=route=="direct")
            states[route+str(n)] = store.kv[:, 2, :, :15].clone()
    assert all(t.shape == (28, 2, 15, 8, 128) and torch.isfinite(t).all() for t in states.values())
    report = dict(revision=REV, ids=ids, scope="A, positions 0..14, independently rebuilt",
                  tests={})
    for a, b in (("direct15", "native17"), ("direct15", "direct17"), ("native15", "native17"),
                 ("gather15", "native15"), ("gather17", "native17"),
                 ("direct15", "gather15"), ("direct17", "gather17")):
        u, v = states[a].float(), states[b].float()
        # Keys are stored after RoPE in both paths.
        delta = (u-v).norm(dim=-1)
        rel = delta/v.norm(dim=-1).clamp_min(1e-6)
        per_layer = (u != v).flatten(1).sum(1)
        at_pos = (u[:, :, 5] != v[:, :, 5]).flatten(1).sum(1)
        values = dict(changed_per_layer=per_layer.tolist(),
                      changed_at_5=at_pos.tolist(), max_relative=rel.max().item(),
                      v5h6_relative=rel[:, 1, 5, 6].tolist(),
                      v5h6_absolute=delta[:, 1, 5, 6].tolist())
        report["tests"][a+"-"+b] = values
        print(a, b, per_layer[:3].tolist(), at_pos[:3].tolist(), rel[14, 1, 5, 6].item())
    # Hold row count fixed while replacing only the future. Also compare
    # the first projections on identical normalized inputs with different M.
    alt = x.clone()
    alt[0, 15:] = torch.tensor([30, 25], device="cuda")
    cache = net(alt, use_cache=True, logits_to_keep=1).past_key_values
    modified = torch.stack([torch.stack((k[0], v[0]), dim=0)
                            for k, v in cache]).transpose(2, 3)
    report["changed_fixed_length"] = int((modified[:, :, :15] != states["native17"]).sum())
    layer = net.model.layers[0]
    def inputs(n):
        e = net.model.embed_tokens(x[:, :n])
        return e, layer.input_layernorm(e)
    e15, z15 = inputs(15)
    e17, z17 = inputs(17)
    pre = dict(embedding=int((e15 != e17[:, :15]).sum()),
               normalized=int((z15 != z17[:, :15]).sum()))
    for name in ("q_proj", "k_proj", "v_proj"):
        op = getattr(layer.self_attn, name)
        short, long = op(z15), op(z17)[:, :15]
        # V is directly stored. Check its projection against both actual caches.
        if name == "v_proj":
            for n, v in ((15, short), (17, long)):
                assert torch.equal(v.reshape(15, 8, 128), states["native"+str(n)][0, 1])
        pre[name] = dict(changed=int((short != long).sum()),
                         at5=int((short[0,5] != long[0,5]).sum()),
                         max_abs=float((short-long).abs().max()))
    report["projection"] = pre
    print(pre, report["changed_fixed_length"])
    save("prefix", report)


if __name__ == "__main__":
    main()
