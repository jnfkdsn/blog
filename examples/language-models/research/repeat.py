"""Keep the first block fixed. Only the last query sees fewer copies of B."""
import csv
import sys

import torch
from trial import WINDOW, pairs, train

COUNTS = (0, 1, 2, 4, 8, 16, 32, 48)


@torch.no_grad()
def compare(model, seed):
    x, y = pairs(16, 12)
    inputs = torch.cat((x[:, -2:-1].expand(-1, 48), x), 1)
    age = torch.arange(64)[:, None] - torch.arange(64)
    first = (age >= 0) & (age < WINDOW)
    results = {n: [] for n in COUNTS}
    largest = 0.
    for part in inputs.split(32):
        h = model.first(model.embed(part), first)
        largest = max(largest, (h[:, :48]-h[:, 3:4]).abs().max().item())
        for n in COUNTS:
            visible = age >= 0
            visible[-1, :48-n] = False
            score = model.output(model.last(h, visible)[:, -1])
            if n == 48:
                torch.testing.assert_close(score, model(part, True), atol=0, rtol=0)
            results[n].append(score)
    # Each n keeps the very same 16 suffix positions visible to the last query.
    for n in COUNTS:
        logits = torch.cat(results[n])
        correct = (logits.argmax(-1) == y).float()
        p1 = logits.softmax(-1)[:, 1]
        yield (seed, n, largest, correct.mean().item(),
               (correct[::2]*correct[1::2]).mean().item(),
               (p1[1::2]-p1[::2]).mean().item())


if __name__ == '__main__':
    torch.set_num_threads(1)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('seed,copies,max_hidden_diff,accuracy,both,delta_p1'.split(','))
    for seed in range(5):
        for _, model in train(seed, True):
            pass
        out.writerows(compare(model, seed))
