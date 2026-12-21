"""Reproduce two input clocks and a time merge with Transformers 5.8.1 on CPU."""

from types import SimpleNamespace as NS

import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as model
from transformers.models.qwen3_omni_moe import processing_qwen3_omni_moe as prep

from sound import acoustic_rows


def features():
    # Only the audio front end. Keep the batch size at 1 and lengths divisible by hop.
    extractor = WhisperFeatureExtractor(
        feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400
    )
    x = np.sin(2 * np.pi * 440 * np.arange(32000) / 16000).astype(np.float32)
    data = extractor(
        x,
        sampling_rate=16000,
        padding=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    assert data.input_features.shape == (1, 128, 200)
    assert data.attention_mask.sum() == 200
    return data.input_features


def timeline():
    # One synthetic video, attached audio. Use single characters in place of special token strings.
    cfg = NS(
        image_token_id=151655,
        video_token_id=151656,
        audio_token_id=151675,
        vision_start_token_id=151652,
        audio_start_token_id=151669,
        position_id_per_seconds=13,
    )
    proxy = NS(
        image_processor=NS(merge_size=2),
        video_processor=NS(merge_size=2),
        audio_token="a",
        video_token="v",
        image_token="i",
        audio_bos_token="(",
        audio_eos_token=")",
        vision_bos_token="[",
        vision_eos_token="]",
    )
    grid = [4, 2, 4]  # 4 temporal groups, each 1 x 2 after merging
    letters = prep.Qwen3OmniMoeProcessor.replace_multimodal_special_tokens(
        proxy,
        ["[v]"],
        iter([26]),
        iter([]),
        iter([np.array(grid)]),
        iter([0.5]),
        True,
        13,
        2,
    )[0]
    mapping = {
        "[": 151652,
        "(": 151669,
        "a": 151675,
        "v": 151656,
        ")": 151670,
        "]": 151653,
    }
    tokens = torch.tensor([[mapping[k] for k in letters]])
    api = model.Qwen3OmniMoePreTrainedModelForConditionalGeneration
    stub = NS(spatial_merge_size=2, config=cfg)
    stub.get_llm_pos_ids_for_vision = api.get_llm_pos_ids_for_vision.__get__(stub)
    pos, delta = api.get_rope_index(
        stub,
        input_ids=tokens,
        attention_mask=torch.ones_like(tokens),
        video_grid_thw=torch.tensor([grid]),
        audio_seqlens=torch.tensor([200]),
        use_audio_in_video=True,
        second_per_grids=torch.tensor([0.5]),
    )
    # Independent list merge. Two leading delimiters set the first position to 2.
    audio = [(2 + i, "a", (2 + i, 2 + i, 2 + i)) for i in range(26)]
    video = [
        (2 + 6.5 * i, "v", (2 + 6.5 * i, 2, 2 + j)) for i in range(4) for j in range(2)
    ]
    expect = sorted(video + audio, key=lambda row: row[0])
    assert letters[2:-2] == "".join(k for _, k, _ in expect)
    assert torch.equal(pos[:, 0, 2:-2].T, torch.tensor([p for _, _, p in expect]))
    print("input sequence", letters, "delta", delta.item())
    print("time order, subtracting two delimiters:")
    print(" ".join(f"{k}{t - 2:g}" for t, k, _ in expect))


if __name__ == "__main__":
    assert transformers.__version__ == "5.8.1"
    print("Mel", list(features().shape))
    lengths = torch.arange(1, 1001)
    ref = torch.tensor([acoustic_rows(n) for n in lengths.tolist()])
    for impl in [prep, model]:
        assert torch.equal(impl._get_feat_extract_output_lengths(lengths), ref)
    print("processor and model lengths 1..1000 OK")
    timeline()
