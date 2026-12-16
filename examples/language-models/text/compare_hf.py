"""Optional offline API comparisons. No checkpoints or external corpora."""
import torch
from torch.nn import functional as F
import tokenizers
import transformers
from tokenizers.models import BPE
from transformers.loss.loss_utils import ForCausalLMLoss
from pairs import RULES, VOCAB, encode, inputs
from reports import BOS, EOS, OUTPUT
from targets import ids, logits_for, shifted


def check_packing():
    # Real decoder blocks, no checkpoint. First seven output rows are tied to
    # the token table; BOS is input-only. Disable both dropout and KV caching.
    from transformers import GPT2Config, GPT2Model
    torch.manual_seed(17)
    config = GPT2Config(vocab_size=8, n_positions=16, n_embd=16, n_layer=2,
                        n_head=2, use_cache=False, attn_implementation="eager",
                        bos_token_id=7, eos_token_id=6)
    net = GPT2Model(config).eval()
    a, b = "始下雨止", "始大雨天止"

    def run(parts, *, isolate=True, restart=True):
        x = torch.cat([ids(s) for s in parts])
        starts = torch.tensor([0] + [len(s) for s in parts[:-1]]).cumsum(0)
        group = torch.cat([torch.full((len(s),), i) for i, s in enumerate(parts)])
        index = torch.arange(len(x))
        pos = index - starts[group] if restart else index
        visible = index[:, None] >= index[None, :]
        if isolate:
            visible &= group[:, None] == group[None, :]
        mask = torch.zeros(visible.shape).masked_fill(~visible, torch.finfo(torch.float32).min)
        h = net(x[None], position_ids=pos[None], attention_mask=mask[None, None])[0][0]
        z = F.linear(h, net.wte.weight[:len(OUTPUT)])
        labels = x.clone()
        labels[starts] = -100
        target = shifted(labels)
        use = target != -100
        return z[use], F.cross_entropy(z[use], target[use], reduction="none")

    za, la = run([a])
    zb, lb = run([b])
    separate, losses = torch.cat([za, zb]), torch.cat([la, lb])
    z, loss = run([a,b])
    assert loss.numel() == 7
    diff = lambda x, y: float((x.detach()-y.detach()).abs().max())
    grad = lambda v: torch.autograd.grad(v.mean(), net.wte.weight)[0]
    left, right = grad(losses), grad(loss)
    for name, u, v in [("logits", separate, z), ("loss", losses, loss), ("wte.grad", left, right)]:
        torch.testing.assert_close(u, v, rtol=1e-5, atol=1e-6)
        print("packed vs separate max abs", name, diff(u,v))
    for flag in ["restart", "isolate"]:
        changed = run([a,b], **{flag:False})[0]
        assert diff(changed[:3], za) < 1e-6 and diff(changed[3:], zb) > 1e-4
        print("without", flag, "B max logit difference", diff(changed[3:], zb))
    x, l = run(["始下雨了止"])
    y, m = run(["始下雨天止"])
    assert diff(x[:3], y[:3]) < 1e-6 and diff(l[2],m[2]) > 1e-4
    print("ending substitution: first three logits / third loss", diff(x[:3], y[:3]), diff(l[2],m[2]))


def main():
    torch.set_num_threads(1)
    print("tokenizers", tokenizers.__version__, "transformers", transformers.__version__,
          "torch", torch.__version__, "CPU")
    for rules in [RULES, RULES[::-1]]:
        tokenizer = tokenizers.Tokenizer(BPE(vocab=VOCAB, merges=rules))
        pairs = 0
        for text in inputs():
            ref = tokenizer.encode(text)
            assert ref.tokens == encode(text, rules)
            assert ref.ids == [VOCAB[p] for p in ref.tokens]
            pairs += 1
        print(rules, "matched", pairs)
    # Only the default alignment of ForCausalLMLoss, no implicit model-specific behavior.
    labels = ids(BOS + "下雨了" + EOS)[None]
    scores = F.pad(logits_for("下雨了"), (0, 0, 0, 1)).float()[None]
    for i in [None, 1, 2, 3, 4]:
        y = labels.clone()
        if i:
            y[:, i] = -100
        actual = ForCausalLMLoss(scores, y, len(OUTPUT))
        expected = F.cross_entropy(scores[0], shifted(y)[0])
        torch.testing.assert_close(actual, expected)
        print(y.tolist(), shifted(y).tolist(), float(actual))
    # Finite, distinct scores expose double shifting without log(0) infinities.
    score = torch.eye(len(OUTPUT))[shifted(labels).clamp_min(0)] * 2
    correct = ForCausalLMLoss(score, labels, len(OUTPUT))
    wrong = ForCausalLMLoss(score, shifted(labels), len(OUTPUT))
    assert wrong > correct
    print("once / twice", float(correct), float(wrong))
    restricted = labels.clone()
    restricted[0, 3] = -100
    scaled = ForCausalLMLoss(scores, restricted, len(OUTPUT), num_items_in_batch=4)
    torch.testing.assert_close(scaled, F.cross_entropy(scores[0], shifted(restricted)[0]) * 3 / 4)
    empty = torch.full_like(labels, -100)
    assert ForCausalLMLoss(scores, empty, len(OUTPUT)).isnan()
    print("explicit divisor 4", float(scaled), "all ignored: nan")
    check_packing()


if __name__ == "__main__":
    main()
