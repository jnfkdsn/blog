"""Observe constexpr shapes and the two Triton JIT cache layers."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import triton
import triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent


@triton.jit
def copy(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, i < n, other=0.)
    tl.store(y + i, value, i < n)


def save_ir(kernel, folder):
    from triton._C.libtriton import ir, nvidia
    folder.mkdir(exist_ok=True)
    for stage in ['ttir', 'ttgir']:
        ctx = ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
        tmp = folder / 'debug.mlir'; tmp.write_text(kernel.asm[stage])
        text = ir.parse_mlir_module(str(tmp.resolve()), ctx).str_nodebug()
        (folder / f'kernel.{stage}.txt').write_text(text + '\n')
        tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parent / 'runs/specialization')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if triton.__version__ != '3.8.0':
        raise RuntimeError('Use Triton 3.8.0')
    cache_parent = args.output / '.cache'; cache_parent.mkdir(exist_ok=True)
    compiled = []; calls = []
    with tempfile.TemporaryDirectory(prefix='session-', dir=cache_parent) as cache:
        os.environ['TRITON_CACHE_DIR'] = str(Path(cache).resolve())
        for block in [128, 256]:
            k = triton.compile(ASTSource(copy, {'x': '*fp32', 'y': '*fp32', 'n': 'i32', 'BLOCK': 'constexpr'},
                                        constexprs={'BLOCK': block}), target=GPUTarget('cuda', 89, 32))
            save_ir(k, args.output / f'offline{block}')
            compiled.append({'block': block, 'hash': k.hash})
        if args.check:
            import torch
            if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
                raise RuntimeError('Checks require sm_89')
            device = torch.cuda.current_device()
            events = []
            previous = knobs.compilation.listener
            def listener(**event):
                events.append({'disk_cache_hit': event['cache_hit']})
            knobs.compilation.listener = listener
            try:
                x = torch.arange(512, device='cuda', dtype=torch.float32)
                y = torch.full((512,), -91., device='cuda')
                sequence = [
                    ('first100', 100, 128, 4, 0, False, False),
                    ('new_values120', 120, 128, 4, 0, False, False),
                    ('aligned128', 128, 128, 4, 0, False, False),
                    ('one', 1, 128, 4, 0, False, False),
                    ('shifted_pointer', 100, 128, 4, 1, False, False),
                    ('block256', 100, 256, 4, 0, False, False),
                    ('warps8', 100, 128, 8, 0, False, False),
                    ('disk_reload', 100, 128, 4, 0, True, False),
                    ('warmup', 100, 128, 4, 0, False, True),
                ]
                for name, n, block, warps, offset, clear, warm in sequence:
                    if name == 'new_values120': x.add_(1000)
                    y.fill_(-91.)
                    if clear: copy.device_caches[device][0].clear()
                    cache_dict, _, _, backend, binder = copy.device_caches[device]
                    before_count = len(cache_dict); before_events = len(events)
                    kwargs = {'BLOCK': block, 'num_warps': warps}
                    px = x[offset:]
                    bound, spec, opts = binder(px, y, n, **kwargs)
                    _, signature, constants, attrs = copy._pack_args(backend, kwargs, bound, spec, opts)
                    k = copy.run(px, y, n, grid=(triton.cdiv(n, block),), warmup=warm, **kwargs)
                    if warm:
                        assert torch.all(y == -91).item()
                    else:
                        torch.testing.assert_close(y[:n], px[:n])
                        assert torch.all(y[n:] == -91).item()
                    save_ir(k, args.output / name)
                    calls.append({'case': name, 'n': n, 'block': block, 'num_warps': warps,
                                  'input_offset': offset, 'specialization': spec, 'signature': signature,
                                  'constexprs': {str(key): value for key, value in constants.items()},
                                  'attrs': {str(key): value for key, value in attrs.items()},
                                  'kernel_hash': k.hash, 'cache_entries_before': before_count,
                                  'cache_entries_after': len(cache_dict), 'compile_events': events[before_events:],
                                  'launched': not warm, 'first_output': y[0].item(), 'guard_preserved': True})
            finally:
                knobs.compilation.listener = previous
    report = {'version': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'fresh_private_disk_cache': True, 'offline': compiled, 'calls': calls,
              'observer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'performance_measured': False}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    for call in calls:
        print(call['case'], call['specialization'], call['compile_events'])
    print('offline variants:', len(compiled), 'observed calls:', len(calls))


if __name__ == '__main__':
    main()
