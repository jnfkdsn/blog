"""Native shared address maps plus explicit producer/shared/consumer kernels."""
import argparse
import collections
import csv
import json
import os
from pathlib import Path
import re
import triton
from triton._C.libtriton import gluon_ir, ir, nvidia
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout, SwizzledSharedLayout
from triton.experimental.gluon._runtime import GluonASTSource
from triton.tools import LinearLayout

HERE = Path(__file__).resolve().parent


@gluon.jit
def shared_copy(x, y, rows, cols, SHARED: gl.constexpr):
    PRODUCER: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    CONSUMER: gl.constexpr = BlockedLayout([1, 1], [32, 1], [1, 4], [0, 1])
    r = gl.program_id(0) * 32 + gl.arange(0, 32, layout=SliceLayout(1, PRODUCER))
    c = gl.program_id(1) * 32 + gl.arange(0, 32, layout=SliceLayout(0, PRODUCER))
    v = gl.load(x + r[:, None] * cols + c[None, :],
                (r[:, None] < rows) & (c[None, :] < cols), other=0)
    shared = gl.allocate_shared_memory(gl.float32, [32, 32], SHARED, v)
    w = shared.load(CONSUMER)
    rr = gl.program_id(0) * 32 + gl.arange(0, 32, layout=SliceLayout(1, CONSUMER))
    cc = gl.program_id(1) * 32 + gl.arange(0, 32, layout=SliceLayout(0, CONSUMER))
    gl.store(y + rr[:, None] * cols + cc[None, :], w,
             (rr[:, None] < rows) & (cc[None, :] < cols))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE.parent / 'runs/shared_layout')
    p.add_argument('--check', action='store_true')
    p.add_argument('--per-phase', type=int, default=1, choices=[1, 2, 4])
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR', str(HERE.parent / '.cache/shared_layout'))
    if triton.__version__ != '3.8.0': raise RuntimeError('Use Triton 3.8.0')
    ctx = ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
    builder = gluon_ir.GluonOpBuilder(ctx)
    records = []
    for name, vec, per, maximum in [('plain', 1, 1, 1), ('xor', 1, args.per_phase, 32),
                                    ('vec4', 4, args.per_phase, 8), ('vec8_phase2', 8, 2, 4)]:
        folder = args.output / name; folder.mkdir(exist_ok=True)
        shared = SwizzledSharedLayout(vec, per, maximum, [1, 0])
        attr = shared._to_ir(builder); ll = builder.to_linear_layout(attr, [32, 32])
        layout = LinearLayout.from_bases([('offset', ll.offset_bases), ('block', ll.block_bases)],
                                        ['dim0', 'dim1'], [32, 32])
        inverse = layout.invert()
        mapping = []
        for i in range(32):
            for j in range(32):
                physical = inverse.apply({'dim0': i, 'dim1': j})
                assert layout.apply(physical) == {'dim0': i, 'dim1': j}
                offset = physical['offset']
                mapping.append({'row': i, 'col': j, 'element_offset': offset,
                                'byte_offset_f32': 4 * offset, 'bank_f32': offset % 32,
                                'bank_f16': (2 * offset // 4) % 32})
        with (folder / 'mapping.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(mapping[0])); writer.writeheader(); writer.writerows(mapping)
        (folder / 'layout.txt').write_text(str(attr) + '\n' + str(layout) + '\n')
        def bank_stats(indices):
            words = collections.defaultdict(set)
            for row in indices: words[row['bank_f32']].add(row['element_offset'])
            return {'banks_used': len(words), 'max_distinct_words_per_bank': max(map(len, words.values()))}
        source = GluonASTSource(shared_copy,
            {'x': '*fp32', 'y': '*fp32', 'rows': 'i32', 'cols': 'i32', 'SHARED': 'constexpr'},
            constexprs={'SHARED': shared})
        kernel = triton.compile(source, target=GPUTarget('cuda', 89, 32), options={'num_warps': 4})
        for ext in ['ttgir', 'llir', 'ptx']: (folder / f'kernel.{ext}').write_text(kernel.asm[ext])
        mod = ir.parse_mlir_module(str((folder / 'kernel.ttgir').resolve()), ctx); mod.context = ctx
        (folder / 'kernel.mlir').write_text(mod.str_nodebug() + '\n')
        selected = [line.strip() for line in kernel.asm['ptx'].splitlines()
                    if any(t in line for t in ['ld.shared', 'st.shared', 'bar.sync'])]
        (folder / 'shared_instructions.txt').write_text('\n'.join(selected) + '\n')
        tests = []
        if args.check:
            import torch
            for rows, cols in [(1, 1), (17, 29), (32, 32), (65, 37)]:
                x = torch.arange(rows * cols, device='cuda', dtype=torch.float32).reshape(rows, cols) * 0.125 - 19
                y = torch.full((rows * cols + 16,), -91, device='cuda', dtype=torch.float32)
                kernel[(triton.cdiv(rows, 32), triton.cdiv(cols, 32), 1)](x, y, rows, cols)
                torch.cuda.synchronize()
                assert torch.equal(y[:rows * cols].reshape(rows, cols), x)
                assert torch.all(y[rows * cols:] == -91).item()
                tests.append({'shape': [rows, cols], 'equal': True, 'guard': True})
        records.append({'case': name, 'vec': vec, 'per_phase': per, 'max_phase': maximum,
                        'native_positions': len(mapping), 'shared_bytes': kernel.metadata.shared,
                        'one_f32_per_lane_row3': bank_stats([row for row in mapping if row['row'] == 3]),
                        'one_f32_per_lane_col3': bank_stats([row for row in mapping if row['col'] == 3]),
                        'shared_instruction_forms': sorted(set(re.findall(r'(?:ld|st)\.shared(?:::[a-z]+)?(?:\.[a-z0-9]+)+', kernel.asm['ptx']))),
                        'gpu_tests': tests})
    report = {'version': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'device_execution': args.check, 'cases': records}
    if args.check: report['device'] = torch.cuda.get_device_name()
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__': main()
