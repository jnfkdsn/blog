"""Exact LongBench retrieval inputs. No passages or answers in the case selector."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import zipfile

TASK = "passage_retrieval_en"
ARCHIVE = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
# THUDM/LongBench 2e00731f, LongBench/config/dataset2prompt.json.
TEMPLATE = (
    "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine "
    "which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract."
    "\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. "
    'The answer format must be like "Paragraph 1", "Paragraph 2", etc.\n\nThe answer is: '
)
LIMIT = 32
CASES = Path(__file__).with_name("cases.json")


def score(response, answers):
    """Return only the numeric fields. LongBench metrics.retrieval_score, then max."""
    found = re.findall(r"\d+", response)
    targets = [re.search(r"Paragraph (\d+)", a)[1] for a in answers]
    grade = max(found.count(t) for t in targets) / len(found) if found else 0.0
    return dict(numbers=found, targets=targets, score=grade)


def rows(path):
    with path.open("rb") as archive:
        if file_digest(archive, "sha256").hexdigest() != ARCHIVE:
            raise ValueError("LongBench data.zip digest differs")
    with zipfile.ZipFile(path) as z:
        return list(map(json.loads, z.read(f"data/{TASK}.jsonl").splitlines()))


def encode(tokenizer, row):
    prompt = TEMPLATE.format(**row)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def describe(i, ids):
    return dict(index=i, length=len(ids),
                sha256=sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())


def cases(tokenizer, archive):
    data = rows(archive)
    for case in json.loads(CASES.read_text())["sample"]:
        i = case["index"]
        ids = encode(tokenizer, data[i])
        if describe(i, ids) != case:
            raise ValueError(f"prompt {i} changed")
        yield i, ids, data[i]["answers"]


if __name__ == "__main__":
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description="Recompute lengths without generating answers")
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    census = [describe(i, encode(tok, row)) for i, row in enumerate(rows(args.archive))]
    print(json.dumps(census, indent=2))
