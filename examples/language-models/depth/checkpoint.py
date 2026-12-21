"""Inspect selected DeepSeek tensors. Only --fetch uses the network."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from mix import EPS, balance, errors


def read(model, args):
    manifest = json.loads(Path(__file__).with_name(model + ".json").read_text())
    base = f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/"
    weights = {}
    total = 0
    for name, meta in manifest['tensors'].items():
        file, start, n = (meta[k] for k in ("file", "offset", "size"))
        dest = args.cache / f"{model}-{file[6:11]}-{start}-{n}"
        if args.local:
            with (args.local / file).open("rb") as stream:
                stream.seek(start)
                data = stream.read(n)
        elif dest.is_file():
            data = dest.read_bytes()
        elif args.fetch:
            data = subprocess.check_output([
                "curl", "-fsSL", "--range", f"{start}-{start+n-1}",
                "--max-filesize", str(max(n, 16384)), "--retry", "3",
                "--connect-timeout", "15", "--max-time", "120", base+file])
        else:
            raise FileNotFoundError(f"{dest} missing. Use --fetch or --local.")
        if len(data) != n or hashlib.sha256(data).hexdigest() != meta['sha256']:
            raise ValueError(f"{name}: check revision and byte range")
        if args.fetch and not dest.is_file():
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[meta["dtype"]]
        weights[name] = torch.frombuffer(bytearray(data), dtype=dtype).view(meta["shape"]).float()
        total += n
    print(model, len(weights), "slices", total, "bytes")
    return weights


def v4(w):
    scale, bias, fn = [w["layers.0.hc_attn_"+k] for k in ("scale", "base", "fn")]
    for token in [55358, 429]:
        x = w[f"embed.weight/{token}"].repeat(4, 1)
        z = (fn @ x.flatten()) * torch.rsqrt(x.square().mean()+EPS)
        pre = (scale[0]*z[:4]+bias[:4]).sigmoid()+EPS
        post = 2*(scale[1]*z[4:8]+bias[4:8]).sigmoid()
        scores = (scale[2]*z[8:]+bias[8:]).view(4, 4)
        print("token", token)
        print("read", pre.tolist(), "sum %.6f" % pre.sum())
        print("write", post.tolist())
        for rounds in [1, 20, 200]:
            c = balance(scores, rounds)
            print(rounds, "row/col %.6g %.6g" % tuple(errors(c)))
            if rounds == 20:
                print("C[source, destination]", c.tolist())
                direct = (c[...,None]*x[:,None,:]).sum(0)
                assert torch.allclose(direct, c.T @ x, atol=1e-7)
                print("same-input scale",c.sum(0).tolist())
                print("spectral %.8f" % torch.linalg.matrix_norm(c.double(),ord=2))


def v3(w):
    aux = "model.layers.61."
    for r in (0, 429, 55358):
        e, h = f"embed_tokens.weight/{r}", f"head.weight/{r}"
        a, b = w["model."+e], w["lm_"+h]
        print(r, "E=E_aux", torch.equal(a,w[aux+e]),
              "W=W_aux", torch.equal(b,w[aux+"shared_head."+h]),
              "E=W", torch.equal(a,b))
    print("final norm equal", torch.equal(w["model.norm.weight"], w[aux+"shared_head.norm.weight"]))
    print("one projection row", w[aux+"eh_proj.weight/0"].numel())


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["v3", "v4"])
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fetch", action="store_true")
    g.add_argument("--local", type=Path, help="local directory of the selected checkpoint")
    options = ap.parse_args()
    (v4 if options.model == "v4" else v3)(read(options.model, options))
