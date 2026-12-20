"""Small conditional memory with explicit suffix keys and one residual stream."""
import unicodedata
import re
import torch
import torch.nn.functional as F

SIZES = [5, 7, 11, 13]
IDS = {"<pad>": 0, "france": 1, "japan": 2, "is": 3, "the": 4, "city": 5, "of": 6}


def compress(token):
    # These inputs are already decoded complete words, no partial byte tokens.
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", token))
    text = "".join(u for u in text if unicodedata.category(u) != "Mn").lower()
    return IDS[re.sub(r"[ \t\r\n]+", " ", text).strip()]


def address(a, b, c):
    two = (3*c) ^ (5*b)
    three = two ^ (7*a)
    return [two % 5, two % 7, three % 11, three % 13]


def indices(ids):
    padded = [0, 0] + ids
    local = [address(*padded[i:i+3]) for i in range(len(ids))]
    return torch.tensor(local) + torch.tensor([0, 5, 12, 23])


def rms(x):
    return F.rms_norm(x, x.shape[-1:], eps=1e-5)


def memory(x, keys, values, kernel, demo, conv_eps=1e-5):
    z = (rms(x) * rms(keys)).sum(-1, keepdim=True) / x.shape[-1]**.5
    if demo:
        z = z.abs().clamp_min(1e-6).sqrt() * z.sign()
    alpha = z.sigmoid()
    u = alpha * values
    # Depthwise kernel, length four and dilation three.
    normalized = F.rms_norm(u, u.shape[-1:], eps=conv_eps)
    conv = F.conv1d(F.pad(normalized.T[None], (9,0)), kernel, groups=x.shape[-1], dilation=3)
    y = u + F.silu(conv[0].T)
    return alpha, u, y


def rolling(u, kernel):
    history = []
    for row in u:
        history.append(rms(row))
        yield sum(kernel[:, 0, 3-j] * history[-1-3*j]
                  for j in range(4) if len(history) > 3*j)
        history = history[-9:]


def run():
    torch.manual_seed(41)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ids = [[compress(t) for t in s.split()] for s in
           ["France is the city of", "Japan is the CITY of"]]
    assert compress("ＣítY") == IDS["city"]
    for triple in ((4,5,6), (4,4,6), (4,12,6)):
        print(triple, address(*triple))
    first, second = map(indices, ids)
    print("absolute addresses", first.tolist(), second.tolist())
    assert torch.equal(first[-1], second[-1])
    table = torch.randn(sum(SIZES), 2, requires_grad=True)
    key, value = [torch.randn(8,4) for _ in range(2)]
    kernel = torch.randn(4,1,4)
    emb = table[first].flatten(1)
    k, v = emb @ key, emb @ value
    # Fix every table lookup. Intervene only on the last hidden state.
    x = torch.randn_like(k)
    x[-1] = k[-1].detach()
    other = x.clone()
    other[-1] *= -1
    for demo in (False, True):
        g, u, y = memory(x, k, v, kernel, demo)
        h, t, z = memory(other, k, v, kernel, demo)
        print("demo", demo, "gates", round(g[-1].item(),6), round(h[-1].item(),6),
              "direct delta", round((u[-1]-t[-1]).norm().item(),6),
              "output delta", round((y[-1]-z[-1]).norm().item(),6))
        for i, last in enumerate(rolling(u, kernel)):
            torch.testing.assert_close(u[i]+F.silu(last), y[i])
        _, _, reset = memory(x[-1:], k[-1:], v[-1:], kernel, demo)
        print("reset last convolution delta", round((reset[-1]-y[-1]).norm().item(),6))
    # Exercise all four taps and wrap-around.
    u = torch.cat([u,u,u], 0)
    direct = F.conv1d(F.pad(rms(u).T[None], (9,0)), kernel, groups=4, dilation=3)[0].T
    torch.testing.assert_close(direct, torch.stack(list(rolling(u, kernel))))
    print("stream and full sequence agree for", len(u), "rows")
    a = indices([4,5,6])[-1]
    b = indices([4,4,6])[-1]
    grad, = torch.autograd.grad(table[a].sum() + 2*table[b].sum(), table)
    print("row gradients", grad[a,0].tolist(), grad[b,0].tolist())
    assert grad[a,0].tolist() == [3,1,1,1] and grad[b,0].tolist() == [3,2,2,2]


if __name__ == "__main__":
    run()
