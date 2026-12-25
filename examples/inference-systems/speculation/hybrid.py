"""Recover the accepted prefix of a hybrid verifier. See ../recovery/hybrid.py."""
from pathlib import Path
import importlib.util
import json
import sys
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "recovery"))
spec = importlib.util.spec_from_file_location("checkpoint", HERE / "recovery/hybrid.py")
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)


@torch.inference_mode()
def run(path, device):
    model = ck.Runner(path, device)
    config = model.config
    prompt = model.ids[:, :32]
    def choose(y):
        return int(y.argmax())
    def tensor(t):
        return torch.tensor([[t]], device=device)
    def advance(cache, ids):
        for token in ids:
            y, cache = model(tensor(token), cache)
        return y, cache

    # Hold the call boundaries fixed, even in the independent reference.
    first, clean = model(prompt)
    start = ck.pack(clean)
    yes = choose(first)
    after, clean = advance(clean, [yes])
    replacement = choose(after)
    bad = int(after.float().topk(2).indices[1])
    assert bad != replacement
    gold, clean = advance(clean, [replacement])
    gold_state = ck.pack(clean)

    proposal = [yes, bad]
    trial = ck.restore(config, start)
    _, trial = advance(trial, proposal)
    rejected = ck.pack(trial)
    assert trial.get_seq_length() == 34
    replayed = ck.restore(config, start)
    _, replayed = advance(replayed, [yes])
    good = ck.pack(replayed)
    results = {}
    for fault in ("none", "recurrent_states", "conv_states", "both"):
        rows = []
        for layer, stale in zip(good, rejected, strict=True):
            if "keys" in layer:
                rows.append({k: v[:, :, :33] for k, v in stale.items()})
            else:
                rows.append({k: stale[k] if fault in ("both", k) else v
                             for k, v in layer.items()})
        c = ck.restore(config, rows)
        assert c.get_seq_length() == 33
        out, c = advance(c, [replacement])
        assert c.get_seq_length() == 34
        dirty = 0
        for l, r in zip(ck.pack(c), gold_state, strict=True):
            assert l.keys() == r.keys()
            for k in l:
                assert torch.isfinite(l[k]).all() and torch.isfinite(r[k]).all()
            dirty += int(any(not torch.equal(l[k], r[k]) for k in l))
        assert torch.isfinite(out).all() and torch.isfinite(gold).all()
        if fault == "none":
            assert dirty == 0 and torch.equal(out, gold)
        results[fault] = dict(different_layers=dirty, top=choose(out), tv=ck.tv(gold, out))
    return dict(model=config.model_type, layers=config.num_hidden_layers,
                torch=str(torch.__version__), transformers=ck.transformers.__version__,
                device=torch.cuda.get_device_name() if device == "cuda" else device,
                prompt=prompt[0].tolist(), proposal=proposal, committed=[yes,replacement],
                snapshot_bytes=ck.size(start), successor=results)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
