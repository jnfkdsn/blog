"""A public checker for an additional row statistic, without a student implementation."""
import argparse
import importlib

CASES = [([0, 1, 17, 32, 33, 75, 127, 128, 129, 256], 1, 263),
         ([251, 4, 0, 32, 197, 255, 2], 0, 256)]


def sample(r,j):
    return (13*j+7*r)%19 - 9


def reference(lengths):
    return [sum(sample(r,j)**2 for j in range(n)) for r,n in enumerate(lengths)]


def test(fn):
    import torch
    from runner import data
    for lengths,off,stride in CASES:
        expected = torch.tensor(reference(lengths), device='cuda',dtype=torch.float32)
        for pad in [float("nan"), 113.0]:
            n = torch.tensor(lengths,device='cuda',dtype=torch.int32)
            x = data(len(lengths),off,stride)
            x.fill_(pad)
            for r,w in enumerate(lengths):
                if w:
                    x[r,:w] = torch.tensor([sample(r,j) for j in range(w)],device=x.device)
            before=x.clone()
            y=torch.full_like(expected,torch.nan)
            fn(x,n,y)
            torch.testing.assert_close(x,before,equal_nan=True,rtol=0,atol=0)
            assert n.tolist()==lengths
            torch.testing.assert_close(y,expected,rtol=0,atol=0)
        print('passed',lengths,'stride',stride)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--module',help="local module exporting run(x, lengths, out)")
    args=p.parse_args()
    if args.module:
        test(importlib.import_module(args.module).run)
    else:
        for lengths,off,stride in CASES:
            print(lengths, "offset",off,"stride",stride,"sum of squares",reference(lengths))
