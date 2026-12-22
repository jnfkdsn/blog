"""Locate the instruction and target passage in one prompt, without exporting text."""

import argparse
from pathlib import Path
import json
import re

from history import leading, quota, PAGE
from prompts import TEMPLATE, describe, CASES, rows
from transformers import AutoTokenizer


def locate(tok, archive, index=8):
    case = next(t for t in json.loads(CASES.read_text())["sample"] if t["index"] == index)
    row = rows(archive)[index]
    prompt = TEMPLATE.format(**row)
    text = tok.apply_chat_template([{"role":"user", "content":prompt}],
                                   tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    tokens = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    assert describe(index, tokens.input_ids) == case
    left = text.index(row["context"])
    spans = list(re.finditer(r"Paragraph (\d+):", row["context"]))
    assert [int(s[1]) for s in spans] == list(range(1,31))
    target = int(row["answers"][0].split()[-1])
    start = left+spans[target-1].start()
    end = left+(spans[target].start() if target < 30 else len(row["context"]))
    def interval(a,b):
        hits = [i for i,(s,t) in enumerate(tokens.offset_mapping) if t>a and s<b]
        return [min(hits), max(hits)+1]
    n = leading(case["length"]-1)
    return dict(index=index, length=case["length"], target=target,
                instruction=interval(text.index(prompt),left),
                passage=interval(start,end), suffix_start=n-PAGE*quota(n))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    t = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    print(json.dumps(locate(t, a.archive)))
