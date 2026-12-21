"""Compare the published configuration with projection names in the original weight map."""
from pathlib import Path
import json
import hashlib
import subprocess
import argparse


def read(args, name, digest):
    url = ('https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/'
           '314113f8a7dadb388215396ba5fbee2c610a04d6/' + name)
    path = args.cache / name.replace('/', '-')
    if args.local:
        data = (args.local/name).read_bytes()
    elif path.exists():
        data = path.read_bytes()
    elif args.fetch:
        data = subprocess.check_output(['curl', '-fsSL', '--max-time', '120', '--retry', '3',
                                        '--max-filesize', '12000000', url])
    else:
        raise FileNotFoundError(f'Use --fetch or --local for {name}')
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Check revision of {name}')
    if args.fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return json.loads(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('.cache/v41'))
    g = parser.add_mutually_exclusive_group()
    g.add_argument('--fetch', action='store_true')
    g.add_argument('--local', type=Path)
    args = parser.parse_args()
    cfg = read(args, 'inference/config.json', '2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809')
    weights = read(args, 'model.safetensors.index.json',
                   '74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8')['weight_map']
    def layers(name):
        return [i for i in range(cfg['n_layers']) if f'layers.{i}.{name}.weight' in weights]
    for name, expected in [
        ('attn.wkv', list(range(cfg['n_layers']))),
        ('attn.compressor.wkv', cfg['kv_source_layers']),
        ('attn.compressor.wgate', [i for i in cfg['kv_source_layers'] if cfg['compress_ratios'][i] > 1]),
        ('attn.indexer.wk', cfg['kv_source_layers']),
        ('attn.indexer.wq_b', cfg['index_source_layers']),
        ('engram.embed', cfg['engram_layer_ids'])]:
        hits = layers(name)
        assert hits == expected
        print(name, hits if len(hits) < 40 else 'all 40')
    print('mtp', sorted({int(k.split('.')[1]) for k in weights if k.startswith('mtp.')}))
    print('candidate source', cfg['candidate_source_layer'], 'top', cfg['index_topk'])
    print('decoder producer layers:', [i for i in cfg['kv_source_layers'] if i >= 20])


if __name__ == '__main__':
    main()
