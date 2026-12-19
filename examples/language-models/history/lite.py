"""First attention layer only. Offline by default. See README for the two input modes."""
import argparse
import hashlib
import math
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from mla import read, rotate

REV = "604d5664dddd88a0433dbae533b7fe9472482de0"
FILE = "model-00001-of-000004.safetensors"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/resolve/{REV}/{FILE}"
# Inclusive ranges in this revision. BF16 offsets include the safetensors header.
PARTS = [
    (419594992, 419660527, "c1ade8f00143bf41bbcaf3402be05488ba9c77093ceae3eaf8db58d0612be206"),
    (839025392, 839029487, "a394e32957a37bbf24301e33f16eed0c2ba469f088bf23d5c8526dde7de61b9b"),
    (973513456, 1001039599, "a93a7b39192b53a53c865151efa6178172ef0029c3d236e8ce989a2bd4cec0a8"),
]


def parts(folder, fetch, shard):
    for start, end, digest in PARTS:
        size = end - start + 1
        dest = folder / f"v2-{start}.bin"
        if shard:
            with shard.open("rb") as f:
                f.seek(start)
                data = f.read(size)
        elif not dest.exists() and fetch:
            with urlopen(Request(URL, headers={"Range": f"bytes={start}-{end}"}), timeout=120) as r:
                if r.status != 206:
                    raise ValueError("range requests unavailable, use --shard")
                data = r.read(size + 1)
        else:
            if not dest.exists():
                raise FileNotFoundError("supply --fetch, --shard, or --dir (see README)")
            data = dest.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"wrong weights or revision at {start}")
        if fetch and not dest.exists():
            folder.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        yield torch.frombuffer(bytearray(data), dtype=torch.bfloat16).double()


def frequencies():
    i = torch.arange(32, dtype=torch.double)
    lo, hi = [32 * math.log(4096 / (2 * math.pi * n), 10000) for n in (32, 1)]
    low, high = math.floor(lo), math.ceil(hi)
    u = ((i - low) / (high - low)).clamp(0, 1)
    return 10000 ** (-i / 32) * (1 - u + u / 40)


def rms(x, gain):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gain


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(".cache/lite"))
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--shard", type=Path)
    origin.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    emb, gain, raw = parts(args.dir, args.fetch, args.shard)
    g, a, b, o, q = raw.split([512, 576*2048, 4096*512, 2048*2048, 3072*2048])
    ids = [3, 1, 4, 1, 5, 9, 2, 6]
    x = rms(emb.view(16, 2048)[ids], gain)
    pos, freq = torch.arange(len(x)), frequencies()
    qc, qr = (x @ q.view(3072, 2048).T).view(-1, 16, 192).split([128, 64], -1)
    c, r = (x @ a.view(576, 2048).T).split([512, 64], -1)
    c = rms(c, g)
    qr, r = rotate(qr, pos, freq), rotate(r[:, None], pos, freq)
    uk, uv = b.view(16, 256, 512).split([128, 128], 1)
    scale = (1 + 0.1 * 0.707 * math.log(40))**2 / math.sqrt(192)
    def output(h):
        return h.flatten(1) @ o.view(2048, 2048).T
    scores, p, heads = read(qc, qr, c, r, uk, uv, scale, False)
    ref = output(heads)
    print("ids", ids, "scale", scale, "rotary", freq[[0, 16, 31]].tolist())
    print("expanded/latent elements per position", 16 * (192 + 128), c.size(1) + r.size(2))
    print("first six channels of final attention output", ref[-1, :6].tolist())
    for sizes in ((8,), (5, 2, 1), (1,)*8):
        at = 0
        errors = torch.zeros(3, dtype=torch.double)
        for size in sizes:
            end = at + size
            z, prob, out = read(qc[at:end], qr[at:end], c[:end], r[:end], uk, uv, scale, True)
            for i, (left, right) in enumerate([(scores[:, at:end, :end], z),
                                                  (p[:, at:end, :end], prob),
                                                  (ref[at:end], output(out))]):
                torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)
                errors[i] = max(errors[i], (left - right).abs().max())
            at = end
        assert at == len(x)
        print("segments", sizes, "max errors (score, probability, output)", errors.tolist())
    wrong = read(qc, qr, c, r, uk, uv, (scale * math.sqrt(192/576)), True)
    print("wrong scale, max probability error", (wrong[1] - p).abs().max().item())


if __name__ == "__main__":
    main()
