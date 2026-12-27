"""Run pinned host selection and instantiate the integer scheduler with a mock blockIdx.
No PyTorch, driver or generated GPU code. Only use a trusted source checkout."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
root = Path(sys.argv[1])
d = root / "deep_gemm/include/deep_gemm"
h = root / "csrc/jit_kernels/heuristics"
parts = {
    d/'common/types.cuh':'515797d6459c97cc49ab917ff6352194f7990af13746d7e02dfb1671370ab1f1',
    h/'config.hpp':'154610000a167b96cd27c9755259001606ae05938f5913665094ba3d4600e7b2',
    h/'utils.hpp':'bfdbe43398c3bf72d9a32b60a832a39924eeddf65fe34de3c4989b6303b9a1c7',
    h/'common.hpp':'c629883eef88c332ae11bc21fc696ccd91999ed0f2b137c1d3249ed7a0b10f14',
    h/'sm90.hpp':'f2a9f9e9e6d224fccc976a33e7ccb6c6e4af65eeb5482ed811997c29e6598f75',
    d/'scheduler/gemm.cuh':'bf25eec12eaf9151e8b0c5331005a495f7cc3451a02a47164c37bcc8030e5894'
}
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"parts.hpp"
    with path.open('w') as stream:
        for file, digest in parts.items():
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"unexpected version: {file}")
            for line in file.read_text().splitlines():
                if not line.startswith(('#include', '#pragma once')):
                    print(line, file=stream)
    exe = Path(tmp)/'run'
    subprocess.run(['g++','-std=c++20','-O1','-I',tmp,str(here/'probe.cpp'),'-o',exe],check=True)
    subprocess.run([exe],check=True)
