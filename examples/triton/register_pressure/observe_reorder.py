"""Run ReorderInstructions alone; these are IR tests, not launchable kernels."""
import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--triton-opt', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=HERE.parent / 'results/register_pressure/reorder')
    parser.add_argument('--cases', nargs='+')
    args = parser.parse_args()
    rows = {}
    for source in sorted((HERE / 'inputs').glob('*.mlir')):
        if args.cases and source.stem not in args.cases:
            continue
        dest = args.out / source.stem
        dest.mkdir(parents=True, exist_ok=True)
        for name, flags in [('before', []), ('after', ['--tritongpu-reorder-instructions'])]:
            p = subprocess.run([str(args.triton_opt.resolve()), str(source.resolve()),
                                *flags, '--verify-each'], text=True, capture_output=True)
            (dest / f'{name}.log.txt').write_text(p.stderr)
            p.check_returncode()
            (dest / f'{name}.mlir').write_text(p.stdout)
        rows[source.stem] = {'verified': True, 'changed': (dest / 'before.mlir').read_text()
                             != (dest / 'after.mlir').read_text()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps({'pass': 'tritongpu-reorder-instructions',
        'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
        'gpu': False, 'cases': rows}, indent=2) + '\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
