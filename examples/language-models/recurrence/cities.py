"""Paired raw-text completions for the chapter 29 checkpoint. Local CPU only."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch
from backbone import inputs, REV

NAMES = (("甲", "乙"), ("小王", "小李"))
CITIES = (("杭州", "苏州"), ("南京", "长沙"))
FORMS = ("plain", "before", "between", "after", "neutral", "rival", "stranger", "first", "last")


@dataclass
class Pair:
    prompts: list
    answers: list


def cases(form):
    # Two members of a pair exchange city names. The question stays fixed.
    for names, cities, reverse, ask in product(NAMES, CITIES, range(2), range(2)):
        if form in ("first", "last") and reverse:
            continue
        a, b = names[::(-1 if reverse else 1)]
        texts, answers = [], []
        noise = "今天下雨了。" * 8
        for x, y in (cities, cities[::-1]):
            left, right = f"{a}住在{x}。", f"{b}住在{y}。"
            who = (a, b)[ask]
            prefix = left + right
            if form == "before":
                prefix = noise + prefix
            if form == "between":
                prefix = left + noise + right
            if form == "after":
                prefix += noise
            if form == "neutral":
                prefix += "今天下雨了。"
            if form == "rival":
                prefix += (right, left)[ask]
            if form == "stranger":
                prefix += f"丙住在{(y, x)[ask]}。"
            if form in ("first", "last"):
                prefix = f"{who}住在{x}。" + f"{who}住在{y}。" * 2
                prefix += "按第一条，" if form == "first" else "按第三条，"
                answers.append(x if form == "first" else y)
            else:
                answers.append((x, y)[ask])
            texts.append(prefix + who + "住在")
        yield Pair(texts, answers)


def encode(tok, pair):
    ids = [tok.encode(s, add_special_tokens=False).ids for s in pair.prompts]
    labels = [tok.encode(s, add_special_tokens=False).ids for s in pair.answers]
    assert all(len(a) == 1 for a in labels)
    for p, seq, ans, lab in zip(pair.prompts, ids, pair.answers, labels):
        assert tok.encode(p + ans, add_special_tokens=False).ids == seq + lab
    different = [i for i, (a, b) in enumerate(zip(*ids, strict=True)) if a != b]
    assert len(different) in (2, 3)
    assert all({ids[0][i],ids[1][i]} == {r[0] for r in labels} for i in different)
    return ids, [v[0] for v in labels], different[0]


@torch.inference_mode()
def run(folder, details):
    import transformers
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.set_num_threads(4)
    tokenizer = inputs(folder)
    print(REV, torch.__version__, transformers.__version__, "cpu FP32, raw text, no cache")
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("mismatched_keys")
    model.eval()
    rows = {}
    def save(i):
        def hook(_, args, out):
            rows[i] = out if isinstance(out, torch.Tensor) else out[0]
        return hook
    for i in (0, 3, 23):
        model.model.layers[i].register_forward_hook(save(i))

    print("form tokens pairs n correct>other top1 both-win mean-gap P(correct) P(other)")
    for form in FORMS:
        pairs = list(cases(form))
        data = [encode(tokenizer, pair) for pair in pairs]
        seqs = torch.tensor([s for ids, _, _ in data for s in ids])
        assert len({tuple(s) for s in seqs.tolist()}) == len(seqs)
        if form == "rival":
            repeated = seqs.clone()
        if form == "stranger":
            assert (seqs != repeated).nonzero()[:, 1].tolist() == [8] * len(seqs)
        if form == "first":
            first = seqs.clone()
        if form == "last":
            assert (seqs != first).nonzero()[:, 1].tolist() == [13] * len(seqs)
        gold = torch.tensor([y for _, labels, _ in data for y in labels])
        rival = gold.view(-1,2).flip(1).flatten()
        logits = []
        for start in range(0, len(seqs), 8):
            block = seqs[start:start+8]
            z = model(input_ids=block, use_cache=False, logits_to_keep=1).logits[:, -1]
            assert torch.isfinite(z).all()
            logits.append(z)
            if not start and form == "plain":
                col = data[0][-1]
                print("example pair", *pairs[0].prompts)
                print("position", col-1, col, len(block[0])-1, "relative L2")
                for i, h in rows.items():
                    d = (h[0] - h[1]).norm(dim=-1) / h[0].norm(dim=-1)
                    assert d[:col].max() < 1e-5
                    print(i, *(f"{d[j]:.7g}" for j in (col-1,col,-1)))
        scores = torch.cat(logits)
        index = torch.arange(len(seqs))
        margin = scores[index,gold] - scores[index,rival]
        ok = margin > 0
        tops = scores.argmax(-1)
        prob = scores.softmax(-1)
        p, q = prob[index,gold], prob[index,rival]
        print(form, seqs.size(1), len(pairs), len(seqs), int(ok.sum()), int((tops==gold).sum()),
              int(ok.view(-1,2).all(1).sum()), f"{margin.mean():.5f}", f"{p.mean():.6g}", f"{q.mean():.6g}")
        if form == "plain":
            for i in range(2):
                print("pair", i, "top", int(tops[i]), "target", int(gold[i]), f"{p[i]:.7g}",
                      "other", int(rival[i]), f"{q[i]:.7g}", "gap", f"{margin[i]:.6f}")
        for ask in range(2):
            indices = [2*i+j for i in range(len(pairs)) if i%2 == ask for j in (0,1)]
            if form not in ("first","last"):
                print("  record", ask+1, "wins", int(ok[indices].sum()), "gap", f"{margin[indices].mean():.5f}")
        if details:
            for i, pair in enumerate(pairs):
                for j in range(2):
                    k = i*2+j
                    print(form, i, j, pair.prompts[j], pair.answers[j], int(tops[k]), float(p[k]),
                          float(q[k]), float(margin[k]), sep="\t", file=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--details", type=argparse.FileType("w", encoding="utf-8"))
    args = parser.parse_args()
    run(args.model, args.details)
