"""Qwen3 offline acquisition. Predictions for each digit are conditioned on that path."""
from pathlib import Path
import sys
import json

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from tasks import NUM, TREE, CONTROL, TEMP, prompt, tasks, draw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure import load, AutoTokenizer
from engine.qwen3 import Group, Forward


def save(folder, name, rows):
    (folder / (name + ".json")).write_text(
        json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )


def collect(net, tok, factors, columns, temp):
    result = []
    for first in range(0, len(factors), 8):
        chunk = factors[first:first+8]
        requests = [tok.encode(prompt(*ab), add_special_tokens=False) for ab in chunk]
        n = len(requests[0])
        assert len(set(map(len, requests))) == 1
        x = torch.tensor([r + [0]*3 for r in requests], device="cuda")
        g = Group.allocate(net, x.repeat_interleave(NUM, 0))
        paths = [dict(answer="", scores=[]) for _ in range(NUM * len(chunk))]
        for j in range(4):
            logits = Forward([(g, 0 if j == 0 else n+j-1, n+j)])(net)
            rows = logits.index_select(1, columns).float().tolist()
            delta = []
            for i, (p, row) in enumerate(zip(paths, rows, strict=True)):
                d, _ = draw(*chunk[i // NUM], i % NUM, j, row, temp)
                p["answer"] += str(d)
                p["scores"].append(row)
                delta.append(d)
            if j < 3:
                g.ids[:, n+j] = columns[delta]
        result.extend(dict(factors=ab, paths=paths[i*NUM:(i+1)*NUM])
                      for i, ab in enumerate(chunk))
    return result


def tree(net, tok, columns, factors):
    # This table defines a separate search problem (full recomputation by depth).
    ids = tok.encode(prompt(*factors), add_special_tokens=False)
    scores = {}
    for depth in range(4):
        for first in range(0, 10**depth, 64):
            keys = [(str(k).zfill(depth) if depth else "")
                    for k in range(first, min(10**depth, first+64))]
            batch = [ids + [15 + int(d) for d in s] for s in keys]
            g = Group.allocate(net, torch.tensor(batch, device="cuda"))
            z = Forward([(g, 0, len(batch[0]))])(net)
            scores.update(zip(keys, z.index_select(1, columns).float().tolist(), strict=True))
    return dict(factors=factors, prompt=ids, scores=scores)


@torch.inference_mode()
def main(weights, out, temp):
    assert temp in (TEMP, 1.15)
    out.mkdir(parents=True, exist_ok=True)
    net, _, meta = load(weights)
    tok = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    cols = list(range(15, 25))
    assert [tok.encode(str(d), add_special_tokens=False) for d in range(10)] == [[i] for i in cols]
    columns = torch.tensor(cols, device="cuda")
    info = {k:meta[k] for k in ("revision", "device", "torch", "cuda", "transformers", "dtype")}
    info.update(temperature=temp, digits=cols, count=NUM, tasks_per_group=8)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        save(out, "meta", info)
        for split, pairs in tasks().items():
            save(out, split, collect(net, tok, pairs, columns, temp))
            print(split, len(pairs), flush=True)
        save(out, "tree", tree(net, tok, columns, TREE if temp == TEMP else CONTROL))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
