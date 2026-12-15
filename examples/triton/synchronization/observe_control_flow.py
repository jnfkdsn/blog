"""Observe Membar joins and loop backedges using the pinned native triton-opt."""
import argparse
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BLOG = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=Path, default=BLOG.parent / 'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    parser.add_argument('--out', type=Path, default=HERE / 'runs/control_flow')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'verification': 'native static analysis only', 'cases': {}}
    for name in ['branch', 'loop_backedge']:
        source = HERE / f'{name}.mlir'
        command = [str(args.opt.resolve()), str(source), '--test-print-membar']
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        (args.out / f'{name}_after.mlir').write_text(result.stdout)
        (args.out / f'{name}.log.txt').write_text(result.stderr)
        report['cases'][name] = {'static_barriers': result.stdout.count('ttg.barrier local')}
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
