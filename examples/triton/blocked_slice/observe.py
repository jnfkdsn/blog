"""Enumerate Blocked and Slice mappings through Triton's C++ layout binding."""
import argparse
import collections
import csv
import itertools
import json
from pathlib import Path

import triton
from triton._C.libtriton import gluon_ir, ir, nvidia
from triton.experimental.gluon.language import BlockedLayout, SliceLayout
from triton.tools import LinearLayout

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parent / 'runs/blocked_slice')
    parser.add_argument('--threads', type=int, nargs=2, default=[4, 8])
    args = parser.parse_args()
    if triton.__version__ != '3.8.0': raise RuntimeError('Use Triton 3.8.0')
    if args.threads[0] * args.threads[1] != 32: parser.error('threads product must be 32')
    args.output.mkdir(parents=True, exist_ok=True)
    ctx = ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
    builder = gluon_ir.GluonOpBuilder(ctx)
    parent = BlockedLayout([1, 2], args.threads, [2, 1], [1, 0])
    cases = [('exact', parent, [8, 16]), ('wide', parent, [8, 32]),
             ('short', parent, [4, 16]), ('rows', SliceLayout(1, parent), [8]),
             ('columns', SliceLayout(0, parent), [16])]
    report = []
    for name, encoding, shape in cases:
        attr = encoding._to_ir(builder)
        ll = builder.to_linear_layout(attr, shape)
        bases = [('register', ll.reg_bases), ('lane', ll.lane_bases),
                 ('warp', ll.warp_bases), ('block', ll.block_bases)]
        dims = [f'dim{i}' for i in range(len(shape))]
        layout = LinearLayout.from_bases(bases, dims, shape)
        rows = []
        for values in itertools.product(*(range(1 << len(v)) for _, v in bases)):
            inputs = dict(zip((k for k, _ in bases), values))
            rows.append(inputs | layout.apply(inputs))
        with (args.output / f'{name}.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        multiplicity = collections.Counter(tuple(row[k] for k in dims) for row in rows)
        assert len(multiplicity) == __import__('math').prod(shape)
        ty = str(builder.get_distributed_ty(builder.get_float_ty(), shape, attr))
        report.append({'case': name, 'shape': shape, 'type': ty, 'positions': len(rows),
                       'local_slots': 1 << len(ll.reg_bases),
                       'copies_per_element': sorted(set(multiplicity.values()))})
    ptype = str(builder.get_distributed_ty(builder.get_float_ty(), [8, 16], parent._to_ir(builder)))
    stype = str(builder.get_distributed_ty(builder.get_float_ty(), [8], SliceLayout(1, parent)._to_ir(builder)))
    etype = str(builder.get_distributed_ty(builder.get_float_ty(), [8, 1], parent._to_ir(builder)))
    source = f'''module attributes {{"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32}} {{
  tt.func @broadcast_sum(%x: {ptype}) -> {ptype} {{
    %s = "tt.reduce"(%x) ({{
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }}) {{axis = 1 : i32}} : ({ptype}) -> {stype}
    %e = tt.expand_dims %s {{axis = 1 : i32}} : {stype} -> {etype}
    %b = tt.broadcast %e : {etype} -> {ptype}
    tt.return %b : {ptype}
  }}
}}
'''
    raw = args.output / 'input.mlir'; raw.write_text(source)
    module = ir.parse_mlir_module(str(raw.resolve()), ctx); module.context = ctx
    (args.output / 'verified.mlir').write_text(module.str_nodebug() + '\n')
    result = {'version': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'threads_per_warp': args.threads, 'cases': report, 'device_execution': False}
    (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
