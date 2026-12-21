"""Test the Qwen3-Omni audio front end and Code2Wav on CPU with selected BF16 checkpoint weights."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F
import transformers
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeCode2WavConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderLayer,
    Qwen3OmniMoeCode2Wav,
    SinusoidsPositionEmbedding,
)

from omni import features

manifest = json.loads(Path(__file__).with_suffix(".json").read_text())


def weights(key, folder, fetch):
    item = manifest[key]
    data = bytearray()
    url = (
        "https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/"
        + item["revision"]
        + "/"
        + item["shard"]
    )
    for name, digest in sorted(
        item["parts"].items(), key=lambda kv: int(kv[0].split("-")[1])
    ):
        _, lo, hi = map(int, name.split("-"))
        assert lo == item["base"] + item["first"] + len(data)
        dest = folder / name
        if not dest.is_file():
            if not fetch:
                raise FileNotFoundError(
                    f"{dest} missing. Use --fetch to download the listed byte ranges."
                )
            folder.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--range",
                    f"{lo}-{hi - 1}",
                    "--retry",
                    "3",
                    "--retry-all-errors",
                    "--connect-timeout",
                    "12",
                    "--max-time",
                    "150",
                    "--max-filesize",
                    str(hi - lo),
                    url,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"unexpected bytes for {name}")
            temp.replace(dest)
        chunk = dest.read_bytes()
        if len(chunk) != hi - lo or hashlib.sha256(chunk).hexdigest() != digest:
            raise ValueError(f"bad local file {dest}")
        data.extend(chunk)
    assert len(data) == item["last"] - item["first"]
    tensors = {}
    for name, row in item["rows"].items():
        lo, hi = row["data_offsets"]
        assert row["dtype"] == "BF16" and lo >= item["first"] and hi <= item["last"]
        tensors[name] = (
            torch.frombuffer(
                data,
                dtype=torch.bfloat16,
                offset=lo - item["first"],
                count=(hi - lo) // 2,
            )
            .view(row["shape"])
            .float()
        )
    print(key, len(tensors), "tensors", len(data), "bytes")
    return tensors


def audio_front(weights):
    def cnn(x):
        shapes = []
        for i in range(1, 4):
            key = f"thinker.audio_tower.conv2d{i}."
            x = F.gelu(
                F.conv2d(
                    x,
                    weights[key + "weight"],
                    weights[key + "bias"],
                    stride=2,
                    padding=1,
                )
            )
            shapes.append(tuple(x.shape[-2:]))
        print("frequency x time", shapes)
        return x

    mel = features()
    x = mel.unsqueeze(1)
    baseline = cnn(x)
    real = cnn(torch.cat(x.split(100, dim=-1), 0))
    assert (baseline.shape[-1], 2 * real.shape[-1]) == (25, 26)
    # An honest single change of the Mel tensor, not recomputed from different waveform samples.
    y = x.clone()
    y[..., 100:] += 1
    changed = cnn(y)
    chunked = cnn(torch.cat(y.split(100, dim=-1), 0))
    assert torch.equal(real[0], chunked[0])
    print("first block max change", float((real[0] - chunked[0]).abs().max()))
    print(
        "one pass last pre-boundary center 96 max change",
        float((baseline[..., 12] - changed[..., 12]).abs().max()),
    )

    return real, chunked


def first_layer(pair, projection, params):
    # The two blocks have 13 rows each. The checkpoint gives all 26 rows one
    # attention window. In a control, explicitly disallow attention across blocks.
    cfg = Qwen3OmniMoeAudioEncoderConfig(**manifest["audio_config"])
    cfg._attn_implementation = "eager"
    layer = Qwen3OmniMoeAudioEncoderLayer(cfg)
    layer.load_state_dict(
        {k.removeprefix("thinker.audio_tower.layers.0."): v for k, v in params.items()},
        strict=True,
    )
    layer.eval()
    position = SinusoidsPositionEmbedding(cfg.max_source_positions, cfg.d_model)(13)
    w = projection["thinker.audio_tower.conv_out.weight"]

    def embed(x):
        # [blocks, channels, frequency, time] -> [blocks, time, channels * frequency]
        z = F.linear(x.permute(0, 3, 1, 2).flatten(2), w)
        return (z + position).flatten(0, 1)

    a, b = map(embed, pair)
    assert a.shape == (26, 1280) and torch.equal(a[:13], b[:13])
    window = 13 * (cfg.n_window_infer // (2 * cfg.n_window))
    assert window == 104
    def check(prefix_rows):
        # Repeat the first embedded block, then append either version of block two.
        prefix = a[:13].repeat(prefix_rows // 13, 1)
        inputs = [torch.cat((prefix, z[13:])) for z in (a, b)]
        length = prefix_rows + 13
        cuts = [0, prefix_rows, length]
        reference = None
        for edges, masked in (([0, length], False), (cuts, False), (cuts, True)):
            bounds = torch.tensor(edges, dtype=torch.int32)
            mask = None
            if masked:
                part = torch.arange(length) >= prefix_rows
                mask = torch.zeros((length, length)).masked_fill(
                    part[:, None] != part[None, :], -torch.inf
                )[None, None]
            outputs = [layer(x, cu_seqlens=bounds, attention_mask=mask)[0] for x in inputs]
            if reference is None:
                reference = outputs
            elif not masked:
                # Only the boundaries changed. This equality is specific to eager 5.8.1.
                assert all(torch.equal(x, y) for x, y in zip(outputs, reference))
            diff = (outputs[0][:prefix_rows] - outputs[1][:prefix_rows]).abs()
            changed = int((diff.amax(-1) > 0).sum())
            print("eager", edges, "mask", masked, "prefix max change", diff.max().item(),
                  "changed rows", changed)
            assert changed == (0 if masked else prefix_rows)

    print("same first 13 rows before attention, configured window", window)
    check(13)
    check(window)


def decode(weights):
    cfg = Qwen3OmniMoeCode2WavConfig(**manifest["config"])
    cfg._attn_implementation = "eager"
    decoder = Qwen3OmniMoeCode2Wav(cfg)
    decoder.load_state_dict(
        {k.removeprefix("code2wav."): v for k, v in weights.items()}, strict=True
    )
    decoder.eval()
    # Random valid indices isolate decoder dependencies. They do not represent an utterance.
    codes = torch.randint(
        0, 2048, (1, 16, 40), generator=torch.Generator().manual_seed(321)
    )
    unit = int(decoder.total_upsample)

    def length(frames):
        n = 4 * frames
        for stride in cfg.upsample_rates:
            n = (n - 1) * stride
        return n

    whole = decoder(codes)
    cut = 32
    stop = length(cut)
    restart = unit * cut
    missing = restart - stop
    assert (
        whole.shape == (1, 1, length(40))
        and unit == 1920
        and torch.isfinite(whole).all()
    )
    print("codes", list(codes.shape), "samples", list(whole.shape))
    print("prefix end (exclusive)", stop, "restart", restart, "gap", missing)
    assert decoder(codes[:, :, :1]).shape[-1] == length(1)
    other = codes.clone()
    other[..., cut:] = (other[..., cut:] + 1) % 2048
    diff = (decoder(other) - whole).abs().flatten()
    print(
        "future change: prefix max %.6g, next 555 max %.6g, rest max %.6g"
        % (diff[:stop].max(), diff[stop:restart].max(), diff[restart:].max())
    )
    assert diff[:stop].max() < 1e-5 and diff[restart:].max() > 1e-6
    prefix = decoder(codes[:, :, :cut])
    assert prefix.shape[-1] == stop
    print(
        "decode prefix separately: max %.6g" % (prefix - whole[..., :stop]).abs().max()
    )
    for keep in [0, 25, 32]:
        chunks = decoder.chunked_decode(codes, chunk_size=cut, left_context_size=keep)
        assert chunks.shape[-1] == length(40) - missing
        torch.testing.assert_close(chunks[..., :stop], prefix, atol=1e-5, rtol=0)
        error = (whole[..., restart:] - chunks[..., stop:]).abs()
        print(
            f"keep {keep}, chunked length {chunks.shape[-1]}, aligned tail max {error.max():.7g} mean {error.mean():.7g}"
        )
        if keep:
            # A length-aware splice. The second block's first sample is indexed
            # from (cut - keep)*unit in the global timeline. Keep the overlap needed at the seam.
            expanded = decoder(codes[..., cut - keep :])
            merged = torch.cat([prefix, expanded[..., length(keep) :]], -1)
            assert merged.shape == whole.shape
            err = (merged - whole).abs()
            print(
                f"trim {length(keep)}, length {merged.shape[-1]}, max {err.max():.7g}, mean {err.mean():.7g}"
            )
            if keep == 32:
                assert err.max() < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--encoder",
        action="store_true",
        help="also test one audio attention layer (59 MB extra)",
    )
    parser.add_argument(
        "--decoder",
        action="store_true",
        help="also run Code2Wav (432 MB of additional weights)",
    )
    args = parser.parse_args()
    assert transformers.__version__ == "5.8.1"
    torch.set_num_threads(4)
    with torch.inference_mode():
        pair = audio_front(
            weights("thinker.audio_tower.conv2d", args.folder, args.fetch)
        )
        if args.encoder:
            first_layer(
                pair,
                weights("thinker.audio_tower.conv_out", args.folder, args.fetch),
                weights("thinker.audio_tower.layers.0", args.folder, args.fetch),
            )
        if args.decoder:
            decode(weights("code2wav", args.folder, args.fetch))
