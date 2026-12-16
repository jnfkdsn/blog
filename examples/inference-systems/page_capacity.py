"""Can the paged model run 4 x 4096 without a resident continuous control?"""

import argparse
import json
from pathlib import Path
import random

import flashinfer
import torch

from engine.device_pages import Store, append
from measure import MIB, load


@torch.inference_mode()
def probe(folder):
    net, tokens, info = load(folder)
    width, batch, history, chunk = 16, 4, 4096, 256
    # Each request takes one more step across a page boundary, then one within
    # the new page. Keep the same spare frame as the three-way comparison.
    count = 1 + batch * ((history + 2 + width - 1) // width)
    workspace = torch.empty(128 * MIB, device="cuda", dtype=torch.uint8)
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    needed = count * width * 112 * 1024
    info.update(
        flashinfer=flashinfer.__version__,
        workspace=workspace.nbytes,
        pool=needed,
        width=width,
        count=count,
        free_before_pool=free,
        reserve=512 * MIB,
        batch=batch,
        history=history,
        chunk=chunk,
    )
    if needed + info["reserve"] > free:
        return dict(info, skipped="paged pool plus reserve")
    order = list(range(count))
    random.Random(31).shuffle(order)
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    store = Store(net, order)
    assert store.kv.nbytes == needed
    names = list(range(batch))
    ids = [
        [tokens[(k + 3 * r) % len(tokens)] for k in range(history + 2)] for r in names
    ]
    for name in names:
        store.pool.open(name)
    for end in range(chunk, history + 1, chunk):
        append(net, store, workspace, names, [s[:end] for s in ids], projection="none")
    steps = []
    for end in (history + 1, history + 2):
        scores = append(net, store, workspace, names, [s[:end] for s in ids])
        assert scores.shape == (batch, net.config.vocab_size)
        assert torch.isfinite(scores).all()
        assert all(store.pool.current(name).length == end for name in names)
        steps.append(
            dict(
                length=end,
                top=scores.argmax(-1).tolist(),
                free_pages=len(store.pool.free()),
            )
        )
    for name in names:
        store.pool.drop(name)
    assert len(store.pool.free()) == count
    return dict(
        info,
        steps=steps,
        all_released=True,
        peak_increment=torch.cuda.max_memory_allocated() - initial,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as out:
        record = probe(args.folder)
        print(json.dumps(record, allow_nan=False, ensure_ascii=False), file=out)
        print(record.get("steps", record.get("skipped")))
