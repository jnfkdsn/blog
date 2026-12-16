"""One request, two ways of computing it. CPU only, random weights, no downloads."""
import json
from pathlib import Path
import sys

import torch

# Share the definition and weights convention with the operator course.
# Adding all of examples/ would also expose triton/ as a Python namespace.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "models"))
from mini_decoder import MiniDecoder


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    return (actual - expected).abs().max().item()


@torch.no_grad()
def generate(model, prompt, draws):
    """A request already tokenized. Draws are uniform variates supplied by the caller."""
    ids = torch.tensor([prompt])
    prefix = ids[:, :0]
    cache = None
    trace = []
    for u in draws:
        assert 0 <= u < 1
        old = prefix.shape[1]
        prefix = torch.cat((prefix, ids), dim=1)
        logits, cache = model(ids, cache)
        # Recompute the same prefix without the cache. Never sample a second time.
        reference, full_cache = model(prefix)
        error = compare(logits, reference[:, old:])
        assert len(cache) == len(full_cache) == len(model.layers)
        for (k, v), (full_k, full_v) in zip(cache, full_cache):
            error = max(error, compare(k, full_k), compare(v, full_v))
        probs = logits[0, -1].softmax(-1)
        cdf = probs.cumsum(0)
        cdf[-1] = 1.0
        token = int(torch.searchsorted(cdf, u, right=True))
        lower = float(cdf[token - 1]) if token else 0.
        trace.append(dict(input=ids[0].tolist(), past=old, logits=list(logits.shape),
                          key=list(cache[0][0].shape),
                          kv_bytes=sum(x.numel()*x.element_size() for pair in cache for x in pair),
                          draw=u, interval=[lower, float(cdf[token])], sampled=token,
                          max_error=error))
        ids = torch.tensor([[token]])
    return trace


@torch.no_grad()
def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = MiniDecoder().double().eval()
    prompt = [2, 5, 7]
    trace = generate(model, prompt, [0.42, 0.09, 0.72, 0.57])
    # Check each row against a prefix that cannot see the future.
    logits, cache = model(torch.tensor([prompt]))
    for i in range(1, len(prompt)):
        early, _ = model(torch.tensor([prompt[:i]]))
        compare(early[0, -1], logits[0, i-1])
    k, v = cache[0]
    # Recover the first head's scores for the last query of the prompt.
    x = model.embedding(torch.tensor([prompt])) + model.position(torch.arange(len(prompt)))
    layer = model.layers[0]
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * layer.norm1
    q = layer.qkv(normalized)[0, -1, :k.size(-1)]
    scores = k[0, 0] @ q / k.size(-1)**0.5
    # A wrong history of the right shape still runs. Check it changes the scores at the output.
    _, other_cache = model(torch.tensor([[2, 5, 8]]))
    token = torch.tensor([[trace[0]['sampled']]])
    good, _ = model(token, cache)
    bad, _ = model(token, other_cache)
    assert not torch.allclose(good, bad)
    # A new request can start afresh, including a one-token prompt.
    generate(model, [9], [0, 0.99])
    print(json.dumps(dict(torch=torch.__version__, device='cpu', dtype='float64', seed=17,
                          head_scores=scores.tolist(), weights=scores.softmax(0).tolist(),
                          trace=trace, wrong_history_max_delta=(bad-good).abs().max().item()), indent=2))


if __name__ == '__main__':
    main()
