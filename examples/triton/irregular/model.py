"""Check incremental decoding and expose the shared SwiGLU reference for MoE."""
import argparse
import json
from pathlib import Path
import sys

import torch

# Adding all of examples/ would also expose triton/ as a Python namespace.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "models"))
from mini_decoder import MiniDecoder, swiglu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/irregular/model.json')
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = MiniDecoder().double().eval()
    ids = torch.tensor([[2, 5, 7, 3, 1], [4, 2, 9, 6, 8]])
    with torch.no_grad():
        full, cache_full = model(ids)
        cache, pieces = None, []
        for i in range(ids.shape[1]):
            y, cache = model(ids[:, i:i+1], cache)
            pieces.append(y)
        incremental = torch.cat(pieces, dim=1)
        torch.testing.assert_close(full, incremental, atol=1e-12, rtol=1e-12)
        altered = ids.clone()
        altered[:, -1] = 12
        changed, _ = model(altered)
        torch.testing.assert_close(changed[:, :-1], full[:, :-1], atol=0, rtol=0)
        x = torch.randn(2, 5, 16, dtype=torch.float64)
        g, u, w = [torch.randn(*s, dtype=torch.float64) for s in ((16,24),(16,24),(24,16))]
        rows = torch.stack([swiglu(row, g, u, w) for row in x.reshape(-1,16)])
        torch.testing.assert_close(rows.reshape_as(x), swiglu(x,g,u,w))
    report = dict(torch=torch.__version__, device='cpu', dtype='float64',
                  token_shape=list(ids.shape), hidden_shape=[2,5,16], logits_shape=list(full.shape),
                  cache_shape_per_layer=list(cache_full[0][0].shape), layers=2,
                  cached_decode_max_error=(full-incremental).abs().max().item(),
                  future_token_changed_prefix_max_error=(changed[:,:-1]-full[:,:-1]).abs().max().item(),
                  ffn_parameters=3*16*24, ffn_matmul_flops=6*10*16*24,
                  checks=['cached decode equals full causal prefill', 'future token leaves prefix unchanged',
                          'SwiGLU batched equals independent rows'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
