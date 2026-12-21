"""Use real BF16 tensors to test the input of the index-key projection. FP32 CPU arithmetic."""
import argparse
from pathlib import Path
import hashlib
import json
import math
import subprocess

import torch
from ced import rms


def load(args):
    meta = json.loads(Path(__file__).with_name('signals.json').read_text())
    out = {}
    for label, part in meta['tensors'].items():
        file, start, n = part['file'], part['offset'], part['size']
        path = args.cache / f'{file[6:11]}-{start}-{n}'
        if args.local:
            with (args.local/file).open('rb') as f:
                f.seek(start)
                data = f.read(n)
        elif path.is_file():
            data = path.read_bytes()
        elif args.fetch:
            url = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{file}"
            data = subprocess.check_output(['curl', '-fsSL', '--retry', '3', '--max-time', '120',
                                            '--connect-timeout', '15', '--range', f'{start}-{start+n-1}',
                                            '--max-filesize', str(max(16384, n)), url])
        else:
            raise FileNotFoundError(f'Use --fetch or --local for {label}')
        if len(data) != n or hashlib.sha256(data).hexdigest() != part['sha256']:
            raise ValueError(f'Unexpected data for {label}')
        if args.fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        assert part['dtype'] == 'BF16'
        out[label] = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).view(part['shape']).float()
    return out


def rotate_tail(x, t):
    # Parameters of the global path. Adjacent pairs, last 64 coordinates only.
    j = torch.arange(32)
    def band(turns):
        return 32 * math.log(65536 / (turns * 2*math.pi)) / math.log(160000)
    start, end = math.floor(band(32)), math.ceil(band(1))
    ramp = ((j-start)/(end-start)).clamp(0, 1)
    freq = 1. / (160000 ** (j/32))
    angle = t * (freq/16 * ramp + freq * (1-ramp))
    z = torch.view_as_complex(x[-64:].reshape(32, 2))
    y = torch.view_as_real(z * torch.polar(torch.ones_like(angle), angle)).flatten()
    return torch.cat((x[:-64], y))


def test(w):
    def weight(name):
        return w['layers.20.attn.'+name+'.weight']
    def index(z):
        return rms(weight('indexer.wk') @ z) * weight('indexer.k_norm')
    for token in [55358, 429]:
        # Deliberately substitute the embedding for a layer input, not a real layer-19 output.
        x = w[f'embed.weight/{token}']
        z = rms(weight('compressor.wkv') @ x) * weight('compressor.norm')
        for t in [0, 1, 1024]:
            main = rotate_tail(z, t)
            key = rotate_tail(index(z), t)
            late = rotate_tail(index(main), t)
            error = (key-late).norm()/key.norm()
            print('id', token, 'position', t, 'relative L2 %.7f' % error)
            assert (float(error) == 0.) == (t == 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('.cache/v41'))
    g = parser.add_mutually_exclusive_group()
    g.add_argument('--fetch', action='store_true')
    g.add_argument('--local', type=Path, help='directory with original .safetensors shards')
    test(load(parser.parse_args()))
