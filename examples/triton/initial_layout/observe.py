"""Run only TTIR -> initial TTGIR, preserving the conversion boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import triton
from triton._C.libtriton import ir, passes, nvidia

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE / 'input.mlir')
    parser.add_argument('--output', type=Path, default=HERE.parent / 'runs/initial_layout')
    parser.add_argument('--warps', type=int, nargs='+', default=[4, 1])
    args = parser.parse_args()
    if triton.__version__ != '3.8.0': raise RuntimeError('Use Triton 3.8.0')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for warps in args.warps:
        ctx = ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
        module = ir.parse_mlir_module(str(args.input.resolve()), ctx); module.context = ctx
        pm = ir.pass_manager(ctx)
        passes.ttir.add_convert_to_ttgpuir(pm, 'cuda:89', warps, 32, 1)
        pipeline = pm.get_pipeline_str()
        pm.run(module, 'initial-layout')
        text = module.str_nodebug() + '\n'
        (args.output / f'warps{warps}.mlir').write_text(text)
        rows.append({'warps': warps, 'pipeline': pipeline,
                     'layout_conversions': text.count('ttg.convert_layout')})
    report = {'version': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'cases': rows, 'device_execution': False}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__': main()
