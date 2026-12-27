"""Change the number of weight addresses in one graph, not the GEMV count."""
import argparse
import json
import torch
from linear import paths, for_input
from bench import device, measure


def run():
    env=device(3536,1900)
    x=torch.randn(512,2048,device='cuda',dtype=torch.float16)[:1]
    w=(torch.randn(6144,2048,device='cuda')/2048**.5).half()
    copies=[w]+[w.clone() for _ in range(5)]
    sets=[for_input(x,b,paths(b))[0] for b in copies]
    def sequence(n,key):
        def call():
            for j in range(6):
                last=sets[j%n][key]()
            return last
        return call
    cases={f'{key}_{n}':sequence(n,key) for n in [1,6] for key in ('fp16','unpack','marlin')}
    for key in ('fp16','unpack','marlin'):
        assert torch.equal(cases[key+'_1'](),cases[key+'_6']())
    if args.profile:
        f=cases[args.profile]
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    else:
        print(json.dumps(dict(env=env,projections=6,time=measure(cases,4))))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--profile',choices=['unpack_1','unpack_6','fp16_1','fp16_6'])
    args=ap.parse_args()
    run()
