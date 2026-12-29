"""Recreate the grammar transitions with vLLM's wrapper and the local Qwen3 tokenizer."""

import argparse
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import vllm
from transformers import AutoTokenizer
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

WIDTH = 151936


def choices(g):
    b = torch.empty((1, WIDTH // 32), dtype=torch.int32)
    g.fill_bitmask(b, 0)
    return (
        np.unpackbits(b.numpy().view(np.uint8), bitorder="little").nonzero()[0].tolist()
    )


def inspect(model):
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    config = SimpleNamespace(
        model_config=None,
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
    )
    backend = XgrammarBackend(config, tokenizer=tok, vocab_size=WIDTH)
    eos = tok.eos_token_id

    def matcher(regex, stop=()):
        return backend.compile_grammar(
            StructuredOutputOptions.REGEX, regex, {eos, *stop}
        )

    g = matcher("(cat|car)")
    ids = {}
    masks = []
    for piece in ["c", "a", "t", ""]:
        allowed = choices(g)
        ids.update({i: tok.decode([i]) for i in allowed})
        masks.append(allowed)
        current = tok.convert_tokens_to_ids(piece) if piece else eos
        assert current in allowed and g.accept_tokens("word", [current])
    assert g.is_terminated()
    h = matcher("(cat|car)")
    assert choices(h) == masks[0]
    whole = tok.convert_tokens_to_ids("cat")
    assert h.accept_tokens("whole", [whole]) and choices(h) == masks[-1]

    digit = matcher("123456789")
    assert digit.accept_tokens("digit", [16])
    prefix = digit.validate_tokens([17, 23])
    assert choices(digit) == [17]
    assert digit.accept_tokens("digit", [17])
    trial = choices(digit)
    digit.rollback(1)
    restored = choices(digit)
    other = matcher("123456789", [17])
    assert other.accept_tokens("conflict", [16])
    return dict(
        vllm=vllm.__version__,
        xgrammar=importlib.metadata.version("xgrammar"),
        eos=eos,
        pieces=ids,
        word=masks,
        whole=whole,
        validated=prefix,
        trial=trial,
        restored=restored,
        with_stop=choices(other),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs/generation",
    )
    a = parser.parse_args()
    assert vllm.__version__ == "0.36.0"
    data = inspect(a.model)
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / "lexicon.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
