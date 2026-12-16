"""One pinned base checkpoint. Keep weights outside the examples directory."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import torch
import transformers

REPO = 'Qwen/Qwen2.5-0.5B'
REV = '060db6499f32faf8b98477b0a26969ef7d8b9987'
HASHES = {
    'config.json': '479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b',
    'generation_config.json': '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8',
    'merges.txt': '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3',
    'model.safetensors': '88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342',
    'tokenizer.json': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
    'tokenizer_config.json': 'c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
}
PROMPT = '法国的首都是'
TEXT = PROMPT + '巴黎。'
IDS = [104328, 9370, 59975, 100132, 106004, 1773]


def directory(fetch=False, config_only=False):
    parser = ArgumentParser()
    parser.add_argument('directory', type=Path)
    if fetch:
        parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    files = ['config.json'] if config_only else list(HASHES)
    if fetch and args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REV, allow_patterns=files, local_dir=args.directory)
    for name in files:
        digest = sha256()
        with (args.directory/name).open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != HASHES[name]:
            raise ValueError(f'Wrong checkpoint file: {name}')
    torch.set_num_threads(1)
    if transformers.__version__ != '4.49.0':
        raise RuntimeError('This reference uses the Transformers 4.49.0 eager implementation.')
    return args.directory


def load(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, local_files_only=True,
        use_safetensors=True, attn_implementation='eager').eval()


if __name__ == '__main__':
    directory(fetch=True)
    print('Verified', REPO, REV, len(HASHES), 'files')
