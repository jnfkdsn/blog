"""Record Attention axis behavior; report numerical failures as diagnostic data.

This is a regression observation, not a passing-correctness example. On the
recorded environment, dim=-2 was rewritten to SDPA and failed the comparison.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import compile_and_dump, gpu_info, new_run, save_json
import torch
from torch._dynamo.utils import counters


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('This observation requires CUDA')
    out = a.out or new_run('stages', 'attention-axis-regression')
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)
    args = tuple(torch.randn(2, 4, 32, 64, device='cuda', dtype=torch.float16)
                 for _ in range(3))
    rows = []
    with torch.no_grad():
        for dim in [-1, -2]:
            def attention(q, k, v):
                return ((q @ k.transpose(-2, -1)) * 0.125).softmax(dim) @ v
            folder = out / ('last_axis' if dim == -1 else 'penultimate_axis')
            counters.clear()
            compiled, dump = compile_and_dump(attention, args, folder / 'trace',
                {'compile_threads': 1, 'triton.cudagraphs': False})
            expected, actual = attention(*args), compiled(*args)
            row = {'dim': dim, 'max_abs_error': (actual - expected).abs().max().item(),
                   'passes_numerics': torch.allclose(actual, expected, atol=2e-3, rtol=2e-2),
                   'attention_rewrites': counters['inductor']['fuse_attention']}
            for name in ['fx_graph_readable.py', 'fx_graph_transformed.py', 'output_code.py']:
                shutil.copy2(Path(dump['dir']) / name, folder / name)
            rows.append(row)
            print(row)
    save_json(out / 'report.json', {'environment': gpu_info(), 'commit': torch.version.git_version,
              'seed': 123, 'shape': [2, 4, 32, 64], 'dtype': 'float16',
              'atol': 2e-3, 'rtol': 2e-2, 'cases': rows,
              'purpose': 'Regression observation; a failed comparison is retained explicitly.'})
    print('Results:', out)


if __name__ == '__main__':
    main()
