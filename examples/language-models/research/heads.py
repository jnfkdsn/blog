"""A two-head factorial intervention and an independent 48-to-1 attention check."""
import math
import torch
from trial import WINDOW, pairs, train

MODES = ((0, 0), (1, 0), (0, 1), (1, 1))


def margin(logits, y):
    return (logits[:, 1]-logits[:, 0])*(2*y-1)


def second(model, h, causal, keep, merge=False):
    """Reconstruct block two. Only the final query's readout is of interest."""
    b, t, _ = h.shape
    layer = model.last
    q, k, v = layer.qkv(layer.before(h)).view(b, t, 3, 2, 8).permute(2, 0, 3, 1, 4)
    if merge:
        # Last query sees one representative (position 47) plus the 16 suffix rows.
        scores = q[:, :, -1:] @ k[:, :, 47:].transpose(-1, -2) / math.sqrt(8)
        scores[..., 0] += math.log(48)
        heads = scores.softmax(-1) @ v[:, :, 47:]
        # Keep the output projection and feed-forward matmul shapes unchanged.
        saved = h.new_zeros(b, 2, t, 8)
        saved[:, :, -1:] = heads
        heads = saved
    else:
        visible = causal.expand(1, 2, t, t).clone()
        for i in (0, 1):
            visible[:, i, -1, :48] = bool(keep[i])
        scores = q @ k.transpose(-1, -2) / math.sqrt(8)
        heads = scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v
    residual = h + layer.out(heads.transpose(1, 2).reshape(b, t, 16))
    normed = layer.after(residual)
    final = residual + layer.ff(normed)
    logits = model.output(final[:, -1])
    if not merge:
        ref = model.output(layer(h, visible)[:, -1])
        torch.testing.assert_close(logits, ref, rtol=0, atol=0)
    return heads[:, :, -1], residual[:, -1], normed[:, -1], final[:, -1], logits


@torch.no_grad()
def evaluate(model, seed):
    x, y = pairs(16, 12)
    repeated = torch.cat((x[:, -2:-1].expand(-1, 48), x), 1)
    age = torch.arange(64)[:, None] - torch.arange(64)
    runs = {key: [] for key in MODES}
    errors = []
    for part in repeated.split(32):
        h = model.first(model.embed(part), (age >= 0) & (age < WINDOW))
        for key in MODES:
            runs[key].append(second(model, h, age >= 0, key))
        ref = runs[1, 1][-1][-1]
        torch.testing.assert_close(ref, model(part, True), atol=0, rtol=0)
        merged = second(model, h, age >= 0, (1, 1), merge=True)[-1]
        assert torch.equal(merged.argmax(-1), ref.argmax(-1))
        errors.append((ref-merged).abs().max().item())
    result = {key: tuple(torch.cat(cols) for cols in zip(*runs[key])) for key in MODES}
    wins = [result[key][-1].argmax(-1) == y for key in MODES]
    assert all(torch.equal(result[i, j][0][:, 0], result[i, 0][0][:, 0]) and
               torch.equal(result[i, j][0][:, 1], result[0, j][0][:, 1]) for i, j in MODES)
    print('seed', seed, 'correct counts', *(int(w.sum()) for w in wins), 'out of', len(x),
          'merged max abs %.8g' % max(errors))
    if seed != 3:
        return
    # First sample in the fixed test order for which both single changes succeed.
    i = int((wins[0] & wins[1] & wins[2] & ~wins[3]).nonzero()[0, 0])
    print('row', i, 'suffix', *x[i].tolist(), 'target', int(y[i]))
    for key in MODES:
        z = result[key][-1]
        print('mask %d%d' % key, 'logits %.6f %.6f' % tuple(z[i]),
              'margin %.6f' % margin(z, y)[i])
    for stage, name in enumerate(('heads', 'after_attention', 'before_ff_norm_output',
                                  'after_ff', 'logits')):
        a, b, c, d = (result[key][stage][i] for key in MODES)
        print(name, 'max abs joint minus additive %.8g' % (d-(b+c-a)).abs().max())
    # Isolate the first non-additive step without changing the whole network.
    norm = model.last.after
    r = torch.stack([result[key][1][i] for key in MODES])
    centered = r - r.mean(-1, keepdim=True)
    scales = (centered.square().mean(-1, keepdim=True) + norm.eps).sqrt()

    def affine(z):
        return norm.weight * z + norm.bias

    actual = torch.stack([result[key][2][i] for key in MODES])
    torch.testing.assert_close(affine(centered / scales), actual)
    a, b, c, d = affine(centered / scales[0])
    err = (d - (b+c-a)).abs().max()
    print('LayerNorm scales', *(f'{s:.6f}' for s in scales.flatten().tolist()))
    print('fixed scale 00 max abs joint minus additive %.8g' % err)
    assert err < 1e-5
    m = [margin(result[key][-1], y)[i] for key in MODES]
    print('additive margin %.6f actual %.6f' % (m[1]+m[2]-m[0], m[3]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    print('visible to heads 0 and 1: 00 10 01 11')
    for seed in range(5):
        for _, model in train(seed, True):
            pass
        evaluate(model, seed)
