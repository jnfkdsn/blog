"""Two controlled Qwen3 experiments, full vocabulary for the tool response."""
import json
import sys
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from tasks import TREE, prompt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure import load, AutoTokenizer
from engine.qwen3 import Forward, Group
from engine.pages import reuse


def response(net, tok):
    head = "Order 17\nAction: reserve\nResult: "
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    old = enc(head)
    out = dict(head=head, old=old, cases=[])
    for tail in ("17 accepted\nReply:", "accepted\nReply:"):
        desired = enc(head + tail)
        common, _, safe = reuse(old, desired, 4)
        def run(start, correct=False):
            g = Group.allocate(net, torch.tensor([desired], device="cuda"))
            if start:
                g.ids[0, :start] = torch.tensor((desired if correct else old)[:start], device="cuda")
                Forward([(g, 0, start)], "none")(net)
            logits = Forward([(g, start, len(desired))])(net)[0]
            return logits, g.store

        def probe(store):
            # Consume all history with the same fixed new token.
            ids = torch.tensor([desired + [13]], device="cuda")
            g = Group.allocate(net, ids)
            g.store[..., :-1, :].copy_(store)
            return Forward([(g, len(desired), len(desired)+1)])(net)[0]

        row = dict(tail=tail, desired=desired, separate=old+enc(tail), common=common, safe=safe)
        ref, kv = run(0)
        later = probe(kv)
        info = []
        for n in sorted({0, safe, common, len(old)}):
            z, store = run(n)
            p = probe(store)
            tv = lambda a, b: float((a.double().softmax(0)-b.double().softmax(0)).abs().sum()/2)
            info.append(dict(n=n, top=int(z.argmax()), tv=tv(z, ref), probe_tv=tv(p, later),
                             kv_diff=(store!=kv).flatten(1).sum(1).tolist()))
        if common < len(old):
            # One changed input. Use exactly the same split for both.
            good, good_store = run(len(old), correct=True)
            bad, bad_store = run(len(old))
            row["matched"] = dict(
                good=int(good.argmax()), bad=int(bad.argmax()), tv=tv(good,bad),
                probe_tv=tv(probe(good_store),probe(bad_store)), good_vs_full=tv(good,ref))
        out["cases"].append(dict(**row, info=info))
    return out


def next_steps(net, tok):
    # Feed explicitly specified solution prefixes, each ending before a four-digit field.
    cases = [prompt(*TREE), "44 * 59 = 44 * 60 - 44 = 2640 - 44 = ",
             "44 * 59 = (40 + 4) * 59 = 2360 + 236 = ",
             "44 * 59 = 44 * 60 - 24 = 2640 - 24 = "]
    out = []
    for text in cases:
        src = tok.encode(text, add_special_tokens=False)
        seq = [src, src]
        ys = ["", ""]
        scores = [[], []]
        for d in "2596":
            g = Group.allocate(net, torch.tensor(seq, device="cuda"))
            z = Forward([(g, 0, len(seq[0]))])(net)[:, 15:25].float().tolist()
            for i, digit in enumerate([int(d), z[1].index(max(z[1]))]):
                scores[i].append(z[i])
                ys[i] += str(digit)
                seq[i] = seq[i]+[15+digit]
        out.append(dict(text=text, length=len(src), paths=ys, scores=scores))
    return out


@torch.inference_mode()
def main(folder):
    net, _, meta = load(folder)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    assert [tok.encode(str(d), add_special_tokens=False) for d in range(10)] == [
        [15+i] for i in range(10)]
    results = {k:meta[k] for k in ("revision","dtype","device","torch","cuda","transformers")}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        results["tool"] = response(net, tok)
        results["steps"] = next_steps(net, tok)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
