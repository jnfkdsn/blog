"""Observe the pinned native analyses; no Python reimplementation of a Pass."""
import argparse
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BLOG = HERE.parents[2]
WORKSPACE = BLOG.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt', type=Path, default=WORKSPACE / 'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    ap.add_argument('--inputs', type=Path, default=HERE)
    ap.add_argument('--out', type=Path, default=BLOG / 'examples/triton/results/alias_liveness')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        ('origins', 'origins.mlir', ['--test-print-alias']),
        ('lifetime', 'lifetime.mlir', ['--test-print-allocation']),
        ('regions_alias', 'regions.mlir', ['--test-print-alias']),
        ('regions', 'regions.mlir', ['--allocate-shared-memory-nv=compute-capability=89 ptx-version=88', '--test-print-buffer-region']),
        ('regions_barriers', 'regions.mlir', ['--test-print-membar']),
    ]
    report = {'triton': '3.8.0', 'commit': 'c01b6774b1865984607d89d89d3a10833de92037', 'execution': 'native analysis only', 'cases': {}}
    for name, filename, flags in jobs:
        command = [str(args.opt.resolve()), str((args.inputs / filename).resolve()), '--mlir-disable-threading', *flags]
        proc = subprocess.run(command, text=True, capture_output=True, check=True)
        (args.out / f'{name}.mlir').write_text(proc.stdout)
        (args.out / f'{name}.log').write_text(proc.stderr)
        remarks = [s.split('remark: ', 1)[1] for s in proc.stderr.splitlines() if 'remark: ' in s]
        (args.out / f'{name}.txt').write_text('\n'.join(remarks) + '\n')
        report['cases'][name] = {'input': filename, 'flags': flags, 'remarks': remarks, 'barriers': proc.stdout.count('ttg.barrier local')}
        print(name, ':', '; '.join(remarks) or f"{report['cases'][name]['barriers']} barriers")
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
