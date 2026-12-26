"""BGE pooling on CPU. Compare identical requests under three batch plans."""

import hashlib
import sys
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModel
from trial_files import save

REV = "7999e1d3359715c523056ef9478215996d62a620"
SHA = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
DOCS = [
    "列车发车前可在车站改签。",
    "下车时请保管车票。",
    "在售票窗口办理退票时，旅客需要出示购票时使用的有效身份证件。退款将按照购票时的付款方式原路返回。",
    "旅客可以通过车站的自助售票机打印报销凭证。办理时请先将购票时使用的证件放在读卡区，核对页面上的车次、日期与出发车站，选择需要的车票，再取走凭证和证件。",
]
Q = "为这个句子生成表示以用于检索相关文章：" + "退票的钱会打到哪里？"
PLANS = {"single": [[0], [1], [2], [3]], "one": [[0, 1, 2, 3]], "two": [[0, 1], [2, 3]]}


@torch.inference_mode()
def run(folder, out):
    torch.set_num_threads(1)
    with (folder / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    net, info = AutoModel.from_pretrained(
        folder,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    net.eval()
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    seqs = [tok.encode(t).ids for t in DOCS + [Q]]
    assert all(s[0] == 101 and s[-1] == 102 and len(s) <= 512 for s in seqs)

    def vector(batch, mask=True):
        width = max(map(len, batch))
        x = torch.tensor([s + [0] * (width - len(s)) for s in batch])
        m = torch.arange(width)[None, :] < torch.tensor(list(map(len, batch)))[:, None]
        h = net(
            input_ids=x,
            attention_mask=(m if mask else torch.ones_like(m)).long(),
            output_hidden_states=True,
        )
        # Final CLS, not pooler_output and not the mean of token vectors.
        v = torch.nn.functional.normalize(h.last_hidden_state[:, 0], dim=-1)
        return v, h.hidden_states

    q, _ = vector([seqs[-1]])
    result = dict(
        revision=REV,
        device="cpu",
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        texts=DOCS + [Q],
        ids=seqs,
        query=q[0].tolist(),
        plans={},
    )
    for name, plan in list(PLANS.items()) + [("open_pad", PLANS["one"])]:
        samples = [None] * 4
        for group in plan:
            vectors, _ = vector([seqs[i] for i in group], name != "open_pad")
            for i, v in zip(group, vectors, strict=True):
                samples[i] = v.tolist()
        result["plans"][name] = dict(groups=plan, vectors=samples)

    # Change the suffix alone, keeping length and every position of the common prefix.
    pair = [tok.encode(t).ids for t in ("列车发车前可在车站改签。", "列车发车前可在车站退票。")]
    assert len(pair[0]) == len(pair[1])
    _, hidden = vector(pair)
    end = next(i for i, (a, b) in enumerate(zip(*pair)) if a != b)
    gaps = [float((h[0, :end] - h[1, :end]).abs().max()) for h in hidden]
    assert gaps[0] == 0 and gaps[1] > 0
    result["prefix"] = dict(ids=pair, shared=end, gaps=gaps)
    save(out, result)
    print("lengths", list(map(len, seqs)), "prefix", end, "gaps", gaps)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
