"""Change Model.forward, run this file, and inspect the printed compiler dumps."""
import os
import json
from datetime import datetime
from pathlib import Path

# Use a new directory so each run keeps its own IR and compiled-code cache.
output = Path(__file__).resolve().parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output / "cache")
os.environ["TRITON_CACHE_DIR"] = str(output / "triton-cache")
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"
os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "0"

import torch


class Model(torch.nn.Module):
    def forward(self, x, y, z):
        return torch.relu(x + y) * z


model = Model().eval().cuda()
torch.manual_seed(0)
inputs = tuple(torch.randn(4096, device="cuda") for _ in range(3))

compiled = torch.compile(
    model,
    backend="inductor",
    fullgraph=True,
    options={"trace.enabled": True, "trace.debug_dir": str(output)},
)

with torch.no_grad():
    expected = model(*inputs)
    actual = compiled(*inputs)  # First call triggers compilation and execution.
    torch.testing.assert_close(actual, expected)
torch.cuda.synchronize()

output.mkdir(parents=True, exist_ok=True)
(output / "run_info.json").write_text(json.dumps({
    "recorded_at": datetime.now().astimezone().isoformat(),
    "torch": torch.__version__, "torch_commit": torch.version.git_version,
    "cuda_runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
    "inputs": [{"shape": list(x.shape), "dtype": str(x.dtype)} for x in inputs],
    "numerical_check": "torch.testing.assert_close passed",
    "source": str(Path(__file__).resolve()),
}, indent=2) + "\n")

print("Outputs match. This script observes compilation; it does not benchmark.")
print(f"PyTorch: {torch.__version__}")
print(f"Run directory: {output}")
for filename in (
    "fx_graph_readable.py", "fx_graph_transformed.py",
    "ir_pre_fusion.txt", "ir_post_fusion.txt", "output_code.py",
):
    for path in sorted((output / "torchinductor").rglob(filename)):
        print(path)
