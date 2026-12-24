"""Lower the hand-written structured operation. Keep the IR for inspection."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def lower(root):
    dest = Path(tempfile.mkdtemp(prefix='contraction-'))
    print('IR directory:', dest)
    here = Path(__file__).resolve().parent
    opt = root/'bin/mlir-opt'
    subprocess.run([opt, here/'contraction.mlir', '--convert-linalg-to-loops',
                    '--canonicalize', '-o', dest/'loops.mlir'], check=True)
    subprocess.run([opt, dest/'loops.mlir', '--convert-vector-to-llvm', '--convert-scf-to-cf',
                    '--convert-to-llvm', '--reconcile-unrealized-casts', '-o', dest/'llvm.mlir'],
                   check=True)
    result = subprocess.check_output([
        root/'bin/mlir-runner', dest/'llvm.mlir', '-e', 'main', '-entry-point-result=void',
        '-shared-libs=' + str(root/'lib/libmlir_c_runner_utils.so')], text=True)
    (dest/'runner.txt').write_text(result)
    print(result, end='')
    if result.split() != (here/'results/expected.txt').read_text().split():
        raise SystemExit("Output differs from results/expected.txt")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='MLIR 20.1.8 installation prefix')
    lower(parser.parse_args().root)
