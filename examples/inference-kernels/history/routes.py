"""Recover K and V independently. Weight ranges are optional; no network access."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch


def read_lite(folder):
    # DeepSeek-V2-Lite revision 604d5664dddd88a0433dbae533b7fe9472482de0.
    # Same BF16 ranges as language-models/history/lite.py.
    for pos, size, digest in [
        (419594992, 65536, "c1ade8f00143bf41bbcaf3402be05488ba9c77093ceae3eaf8db58d0612be206"),
        (839025392, 4096, "a394e32957a37bbf24301e33f16eed0c2ba469f088bf23d5c8526dde7de61b9b"),
        (973513456, 27526144, "a93a7b39192b53a53c865151efa6178172ef0029c3d236e8ce989a2bd4cec0a8")]:
        if folder.is_file():
            with folder.open('rb') as f:
                f.seek(pos)
                data = f.read(size)
        else:
            data = (folder / f"v2-{pos}.bin").read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"wrong revision or byte range at {pos}")
        yield torch.frombuffer(bytearray(data), dtype=torch.bfloat16).double()


def from_lite(folder, length=4096, m=256):
    emb, gain, raw = read_lite(folder)
    norm, down, up, out, wq = raw.split([512, 576*2048, 4096*512, 2048*2048, 3072*2048])
    ids = torch.randint(0, 16, (length+m,), generator=torch.Generator().manual_seed(271))
    x = emb.reshape(16, 2048)[ids]
    def rms(y, w):
        return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * w
    def rotate(y, start):
        lo = math.floor(32 * math.log(4096/(2*math.pi*32), 10000))
        hi = math.ceil(32 * math.log(4096/(2*math.pi), 10000))
        i = torch.arange(32, dtype=torch.float64)
        z = ((i-lo)/(hi-lo)).clamp(0, 1)
        theta = 10000**(-i/32)*(1-z+z/40)
        angle = torch.arange(start, start+y.shape[1])[:, None]*theta
        a, b = y[..., ::2], y[..., 1::2]
        return torch.stack((a*angle.cos()-b*angle.sin(), b*angle.cos()+a*angle.sin()), -1).flatten(-2)
    x = rms(x, gain)
    qc, qr = (x[length:] @ wq.view(-1, 2048).T).view(m, 16, 192).transpose(0, 1).split([128, 64], -1)
    z, kr = (x[:length] @ down.view(-1, 2048).T).split([512, 64], -1)
    uk, uv = up.view(16, 256, 512).split(128, 1)
    scale = (1 + .1*.707*math.log(40))**2 / math.sqrt(192)
    args = (qc, rotate(qr, length), rms(z, norm), rotate(kr[None], 0), uk, uv)
    return args, scale, out.view(2048, 2048)


def contract(data, scale, early_k, early_v):
    q, qr, z, kr, uk, uv = data
    if early_k:
        k = z @ uk.mT
    else:
        q, k = q @ uk, z
    scores = (q @ k.mT + qr @ kr.mT) * scale
    prob = scores.softmax(-1)
    if early_v:
        return prob @ (z @ uv.mT)
    return (prob @ z) @ uv.mT


def check(data, scale, out=None):
    ref = contract(data, scale, True, True)
    def finish(y):
        return y if out is None else y.transpose(0, 1).flatten(1) @ out.T
    result = {}
    for name, k, v in routes:
        cur = contract(data, scale, k, v)
        torch.testing.assert_close(cur, ref, rtol=1e-9, atol=1e-10)
        result[name] = (finish(cur)-finish(ref)).abs().max().item()
    wrong = contract(data, (data[2].shape[-1]+data[1].shape[-1])**-.5, False, False)
    result['wrong_scale_max_after_output'] = (finish(wrong)-finish(ref)).abs().max().item()
    return result


routes = [('KV', True, True), ('K', True, False), ('V', False, True), ('none', False, False)]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lite', type=Path)
    ap.add_argument('--gpu', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(51)
    dims = [(2, 5, 4), (2, 5, 2), (9, 6), (1, 9, 2), (2, 4, 6), (2, 3, 6)]
    tiny = [torch.randn(s, dtype=torch.float64) for s in dims]
    record = {'small':check(tiny, 6**-.5)}
    if args.lite:
        data, scale, out = from_lite(args.lite)
        record['lite'] = check(data, scale, out)
        record['scale'] = scale
    if args.gpu:
        if not args.lite:
            ap.error('supply --lite for the GPU comparison')
        from timing import device, measure
        record['device'] = device(3200)
        record['gpu'] = {}
        for m in [1, 16, 64, 128, 164, 192, 256]:
            sub = [a[:, :m] if i < 2 else a for i, a in enumerate(data)]
            ref = contract(sub, scale, True, True)
            half = [a.cuda().half().contiguous() for a in sub]
            cases = {n: (lambda k=k, v=v: contract(half, scale, k, v)) for n, k, v in routes}
            timing = measure(cases, repeat=4)
            for key, fn in cases.items():
                diff = fn().double().cpu()-ref
                rel = (diff.norm()/ref.norm()).item()
                assert rel < .02
                timing[key].update(relative=rel, maximum=diff.abs().max().item())
            record['gpu'][m] = timing
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
