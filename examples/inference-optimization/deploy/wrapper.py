"""Read selected statements from the local AOTInductor package, without loading it."""

import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile


def inspect(binary):
    with ZipFile(binary) as z:
        (wrapper,) = [n for n in z.namelist() if n.endswith(".wrapper.cpp")]
        lines = z.read(wrapper).decode().splitlines()
    patterns = {
        "input_checks": r"if \(.*_size\[\d\]|getenv\(.AOTI_RUNTIME_CHECK_INPUTS|check_input_[01]\(input_handles",
        "alignment": r"if \(.*data_ptr\(\).*16|aoti_torch_clone_preserve_strides\(arg",
        "projection": r"int64_t s\d+ = arg1_1_size\[0\]|int64_t int_array_\d+\[\] =|aoti_torch_cuda_addmm_out\(buf",
    }
    return {
        k: [[i, s.strip()] for i, s in enumerate(lines, 1) if re.search(p, s)]
        for k, p in patterns.items()
    }


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=1))
