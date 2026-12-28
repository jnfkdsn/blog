"""Extract shapes and boundaries without publishing model code or cache paths."""

import ast
import json
import re
import sys
from pathlib import Path


def describe(d):
    source = (d / "computation_graph.py").read_text()
    modules = re.split(r"(?m)^    class submod_\d+\(torch.nn.Module\):", source)[1:]
    sizes = []
    for i, s in enumerate(modules):
        layers = re.findall(r"model.layers.(\d+).self_attn.attn['\"]", s)
        shapes = re.findall(r': "bf16\[([^"]+)\]" = torch._C._nn.linear\(', s)
        sizes.append(
            dict(
                part=i,
                attention="torch.ops.vllm.unified_attention_with_output(" in s,
                layers=layers,
                linear=shapes,
            )
        )
    cache = ast.literal_eval((d / "vllm_compile_cache.py").read_text())
    return dict(parts=sizes, artifacts=[v[0] for v in cache.values()])


if __name__ == "__main__":
    print(json.dumps(describe(Path(sys.argv[1])), indent=1))
