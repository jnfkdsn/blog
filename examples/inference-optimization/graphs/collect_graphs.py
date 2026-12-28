"""Shared collection for the four replay chapters. No timing inside a trace."""
import sys
import json
from pathlib import Path

course = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(course / 'partition'))
sys.path.insert(0, str(course / 'capture'))
from probe import root, save, trace


def launches(label, action):
    _, kernels = trace(label, action)
    events = json.loads((root / (label + '.trace')).read_text())['traceEvents']
    runtime = [
                 row['name'].split('_v')[0] for row in events if row.get('cat') == 'cuda_runtime'
                 and row['name'].startswith(('cudaGraphLaunch', 'cudaLaunchKernel',
                                              'cudaMemcpy', 'cudaStreamSynchronize'))]
    driver = [row["name"] for row in events if row.get("cat") == "cuda_driver"
              and "Launch" in row["name"]]
    return dict(runtime=runtime, driver=driver, kernels=kernels)
