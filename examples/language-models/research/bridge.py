"""A one-position intervention at the boundary of the local receptive field."""
from statistics import mean
import csv
import sys
from pathlib import Path
import torch
from trial import pairs, cost, train, STEPS, BATCH


@torch.no_grad()
def patch(model, distance):
    x, _ = pairs(16, distance)
    mask = torch.arange(16)[:, None] - torch.arange(16)
    mask = (mask >= 0) & (mask < 4)
    hidden = model.first(model.embed(x), mask)

    def finish(z):
        return model.output(model.last(z, mask)[:, -1])

    # Within a pair, A differs while B, the query and the other tokens stay fixed.
    left, right = hidden[0::2], hidden[1::2]
    counter = left.clone()
    counter[:, 12] = right[:, 12]
    logits = finish(left)
    changed = finish(counter)
    expected = finish(right)
    if distance == 6:
        torch.testing.assert_close(changed, expected, rtol=0, atol=0)
    if distance == 7:
        assert torch.equal(left[:, 12:], right[:, 12:]) and torch.equal(logits, expected)
    print('d', distance, 'mean abs logit change %.7f remaining %.7f' %
          ((logits-changed).abs().mean(), (expected-changed).abs().mean()))


def summary(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    print('train test step length distance accuracy(%) cross-entropy seeds(%)')
    def show(train, wide, step, t, d):
        group = [r for r in rows if (r['train'],int(r['wide']),int(r['step']),int(r['T']),int(r['d']))
                 == (train,wide,step,t,d)]
        assert sorted(int(r['seed']) for r in group) == list(range(5))
        acc = [100*float(r['accuracy']) for r in group]
        print(train, wide, step, t, d, '%.4f %.6f' % (mean(acc),mean(float(r['loss']) for r in group)),
              *['%.3f' % v for v in acc])
    for train in ['local','global']:
        for wide in [0,1]:
            for d in (6,12):
                show(train,wide,160,16,d)
    match = STEPS*cost(False)//cost(True)
    print('budgets, local / matched global / full global',
          cost(False)*BATCH*STEPS,cost(True)*BATCH*match,cost(True)*BATCH*STEPS)
    for step in (20,40,80,match):
        show('local',0,step,16,6)
        show('global',1,step,16,12)
    for train, wide in [('local',1),('global',1),('copy',1)]:
        for t,d in ((8,2),(16,12),(64,12),(64,60)):
            show(train,wide,160,t,d)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for _, model in train(0,False):
        pass
    for d in (5,6,7):
        patch(model,d)
    summary(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results/interventions.csv')
