"""Native canonicalization, CSE, and Triton Combine checkpoints."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--triton-opt', type=Path, default=HERE.parents[3] / 'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    p.add_argument('--output', type=Path, default=HERE.parent / 'runs/canonicalization')
    p.add_argument('--input', type=Path)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.input] if args.input else [HERE / (n + '.mlir') for n in ['cleanup', 'offsets', 'broadcast_reduce']]
    rows = []
    for path in paths:
        folder = args.output / path.stem; folder.mkdir(exist_ok=True)
        stages = [('before', []), ('after', ['--triton-combine'])]
        if path.stem == 'cleanup':
            stages = [('before', []), ('canonical', ['--canonicalize']), ('cse', ['--canonicalize', '--cse'])]
        records = {}
        for name, flags in stages:
            cmd = [str(args.triton_opt.resolve()), str(path.resolve()), *flags, '--verify-each']
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            (folder / (name + '.mlir')).write_text(result.stdout)
            counts = {}
            for fn, body in re.findall(r'tt.func @(\w+)\(.*?\{\n(.*?)\n  }', result.stdout, re.S):
                counts[fn] = {op: len(re.findall(re.escape(op) + r'(?:\s|\")', body)) for op in ['tt.addptr', 'arith.addi', 'tt.reduce', 'tt.dot', 'arith.mulf']}
            records[name] = counts
        rows.append({'case': path.stem, 'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'stages': records})
    report = {'commit': 'c01b6774b1865984607d89d89d3a10833de92037', 'binary_sha256': hashlib.sha256(args.triton_opt.read_bytes()).hexdigest(), 'cases': rows, 'device_execution': False}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
