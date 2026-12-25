"""Tokenize an extended prefix vs append to a fixed prefix, no model required."""
from pathlib import Path
import sys
from tokenizers import Tokenizer

for label,folder in zip(("Qwen3", "Qwen3.5"),sys.argv[1:],strict=True):
    tok=Tokenizer.from_file(str(Path(folder)/"tokenizer.json"))
    def ids(s):
        return tok.encode(s,add_special_tokens=False).ids
    left="今天天气真"
    right="好。"
    fixed=ids(left)
    full=ids(left+right)
    both=fixed+ids(right)
    assert tok.decode(full)==tok.decode(both)==left+right
    print(label, "once", full, [tok.decode([x]) for x in full])
    print("fixed", fixed, "append", ids(right), "same IDs", full==both)
