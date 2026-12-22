"""Post-hoc control on LongBench row 8. Keep the target visible, exchange earlier pages."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from collect import dense, step, Layer, STOP, MIB, load, live_bytes
from history import PAGE
from locate import locate
from prompts import cases, LIMIT, score


@torch.inference_mode()
def compare(net, tok, ids, answers, layout, old_start, pages):
    length = len(ids)-1
    width = pages*PAGE
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 112*1024*(length+LIMIT)+1024*MIB:
        raise RuntimeError("insufficient room for control")
    g = dense(net, ids)
    for i in range(len(g.store)):
        layer = Layer(g.store[i][:, 0], length, "full" if i < 2 else "tail")
        if i >= 2:
            assert layer.start == layout["suffix_start"]
            assert old_start+width <= layer.start and layer.start+width <= layout["passage"][0]
            # Keys already have their original RoPE. All retained rows are visible.
            layer.buffer[:, :, :width].copy_(g.store[i][:, 0, :, old_start:old_start+width, :])
        g.store[i] = layer
    pred = []
    for j in range(LIMIT):
        if j:
            g.ids[0, length+j] = pred[-1]
        pred.append(int(step(net, g, length+j).argmax()))
        if pred[-1] in STOP:
            break
    return dict(replaced=width, taken_from=old_start, stored=live_bytes(g),
                generated=len(pred), stopped=pred[-1] in STOP, first=pred[0],
                **score(tok.decode(pred, skip_special_tokens=True), answers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    net, _, _ = load(args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pos = locate(tok, args.archive)
    i, ids, answers = next(t for t in cases(tok, args.archive) if t[0] == pos["index"])
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = [compare(net, tok, ids, answers, pos, begin, pages)
                  for begin,pages in [(0,0), (0,1), (16,1), (4096,1), (0,2), (4096,2)]]
    assert len({t["stored"] for t in result}) == 1
    print(json.dumps(dict(**pos, variants=result), indent=2))
