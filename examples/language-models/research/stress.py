"""Length, placement and a misleading hint. Keep the suffix fixed when extending it."""
import csv
import sys
import torch
from trial import pairs, train


@torch.no_grad()
def evaluate(model, label, seed, writer):
    x, y = pairs(16, 12)
    hint = x[:, -2] - 2
    agree = y == hint
    assert torch.equal(hint,torch.tensor([0,0,1,1]).repeat(64))
    ordinary = torch.randint(4,10,(64,48),generator=torch.Generator().manual_seed(812))
    ordinary = ordinary.repeat_interleave(4,0)
    long = torch.cat((ordinary,x),1)
    moved = long.clone()
    moved[:,[3,51]] = moved[:,[51,3]]
    assert torch.equal(moved[:,3],y)
    repeated = torch.cat((x[:,-2:-1].expand(-1,48),x),1)
    for kind, inputs in [('base',x),('long',long),('move',moved),('repeat',repeated)]:
        logits = torch.cat([model(part,True) for part in inputs.split(32)])
        p = logits.softmax(-1)
        ok = (logits.argmax(-1)==y).float()
        # Among backgrounds with a given hint, did changing A flip both predictions correctly?
        both = ok[::2]*ok[1::2]
        effect = (p[1::2,1]-p[::2,1]).mean()
        writer.writerow([seed,label,kind,*[round(float(v),6) for v in
            (ok.mean(),ok[agree].mean(),ok[~agree].mean(),both.mean(),effect)]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('seed,train,test,accuracy,agree,conflict,both,delta_p1'.split(','))
    for seed in range(5):
        for label in ('local','global','copy'):
            for _, model in train(seed, label!='local', label=='copy'):
                pass
            evaluate(model,label,seed,w)
