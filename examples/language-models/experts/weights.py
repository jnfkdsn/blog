"""Read only the selected intervals of the two pinned safetensors checkpoints."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import torch

HERE = Path(__file__).resolve().parent
SOURCES = {
    "q": ("Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7"),
    "n": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "2dc98e2afe4face0e4ce40972a915c45368bd34a"),
}


def part(root, model, meta):
    return root / f"{model}{meta['file'][6:11]}-{meta['offset']}-{meta['size']}"


def check(data, meta):
    if len(data) != meta["size"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError(f"wrong slice of {meta['file']} at {meta['offset']}")


def prepare(root, model, local=None):
    root.mkdir(exist_ok=True, parents=True)
    repo, rev = SOURCES[model]
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    manifest = json.loads((HERE / (model + ".json")).read_text())
    assert (manifest["repo"], manifest["revision"]) == (repo, rev)

    def receive(meta):
        dest = part(root, model, meta)
        if dest.is_file():
            check(dest.read_bytes(), meta)
            return
        first, size = meta["offset"], meta["size"]
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            if local is not None:
                with (local / meta["file"]).open("rb") as stream:
                    stream.seek(first)
                    path.write_bytes(stream.read(size))
            else:
                subprocess.run(["curl", "-fsSL", "--range", f"{first}-{first+size-1}",
                                "--max-filesize", str(max(size, 16384)), "--retry-all-errors", "--retry", "5",
                                "--connect-timeout", "15", "--max-time", "240",
                                base + meta["file"], "-o", str(path)], check=True)
            check(path.read_bytes(), meta)
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)

    tensors = manifest["tensors"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(receive, tensors.values()))
    print(model, len(tensors), "slices,", sum(m["size"] for m in tensors.values()), "bytes")


def load(root, model):
    """No network. Offsets in the manifest count from byte zero, including the header."""
    manifest = json.loads((HERE / (model + ".json")).read_text())
    params = {}
    for key, meta in manifest["tensors"].items():
        data = bytearray(part(root, model, meta).read_bytes())
        check(data, meta)
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[meta["dtype"]]
        params[key] = torch.frombuffer(data, dtype=dtype).view(meta["shape"]).float()
    return manifest["tokens"], params


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--local", type=Path, help="folder with full original shards")
    args = parser.parse_args()
    prepare(args.cache, args.model, args.local)
