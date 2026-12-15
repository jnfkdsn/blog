"""Run shared allocation on lifetime, alignment, scratch and control-flow inputs."""
import argparse
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
BLOG = HERE.parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt', type=Path, default=BLOG.parent / 'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    ap.add_argument('--out', type=Path, default=BLOG / 'examples/triton/results/shared_allocation')
    ap.add_argument('--alignment', type=int, default=8192)
    ap.add_argument('--input-dir', type=Path, default=HERE,
                    help='Read a copied input set for local exercises.')
    args = ap.parse_args()
    source = (args.input_dir / 'input.mlir').read_text()
    lines = source.splitlines()
    u = next(i for i, s in enumerate(lines) if '%u = ' in s)
    lines[u], lines[u+1] = lines[u+1], lines[u]
    scratch = (args.input_dir / 'scratch.mlir').read_text()
    slines = scratch.splitlines()
    cvt = next(i for i, s in enumerate(slines) if '%c = ' in s)
    slines[cvt], slines[cvt+1] = slines[cvt+1], slines[cvt]
    cases = {
        'reuse': source,
        'overlap': '\n'.join(lines) + '\n',
        'aligned': source.replace('ttg.local_alloc %y :', f'ttg.local_alloc %y {{alignment = {args.alignment} : i32}} :'),
        'scratch_live': scratch,
        'scratch_reuse': '\n'.join(slines) + '\n',
    }
    for source in (args.input_dir / 'control_flow.mlir').read_text().split('// -----'):
        name = re.search(r'tt.func @(\w+)', source)[1]
        cases[name] = source.strip() + '\n'
    report = {'triton': '3.8.0', 'commit': 'c01b6774b1865984607d89d89d3a10833de92037', 'target': 'cuda:89', 'cases': {}}
    for name, source in cases.items():
        folder = args.out / name; folder.mkdir(parents=True, exist_ok=True)
        before = folder / 'before.mlir'; before.write_text(source)
        flags = ['--mlir-disable-threading', '--allocate-shared-memory-nv=compute-capability=89 ptx-version=88']
        proc = subprocess.run([str(args.opt.resolve()), str(before.resolve()), *flags], capture_output=True, text=True, check=True)
        (folder / 'after.mlir').write_text(proc.stdout)
        (folder / 'allocation.txt').write_text(proc.stderr)
        sync = subprocess.run([str(args.opt.resolve()), str(before.resolve()), '--test-print-membar'], capture_output=True, text=True, check=True)
        (folder / 'with_barriers.mlir').write_text(sync.stdout)
        total = int(re.search(r'ttg.shared = (\d+)', proc.stdout)[1])
        offsets = [int(n) for n in re.findall(r'allocation.offset = (\d+)', proc.stdout)]
        report['cases'][name] = {'shared_bytes': total, 'allocation_offsets_in_operation_order': offsets, 'barriers': sync.stdout.count('ttg.barrier local'), 'flags': flags}
        print(name, report['cases'][name])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
