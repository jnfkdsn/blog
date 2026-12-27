"""Run with the shared library built from group.cu for this GPU."""
import ctypes as c
import json
from pathlib import Path
import sys

import torch
from schedule import CASES, jobs, assign
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'history'))
from timing import device, measure

POLICIES = {"range":0, "stripe":1, "claim1":2, "claim4":4}


def run(launch, count):
    items = jobs(count)
    tasks = torch.tensor(items, dtype=torch.int32, device='cuda')
    x = torch.randn(256,512,device='cuda')
    weights = torch.randn(16,256,512,device='cuda')
    ref = torch.cat([a @ b.T for a,b in zip(x.double().split(count),weights.double())]).float()
    head = torch.empty(1,device='cuda',dtype=torch.int32)
    trace = torch.empty(len(items),5,device='cuda',dtype=torch.int64)
    outputs = {key:torch.empty_like(ref) for key in POLICIES}

    def call(key, record=0):
        if POLICIES[key] >= 2:
            head.zero_()
        y = outputs[key]
        rc = launch(POLICIES[key],record,len(items),
                    *(t.data_ptr() for t in (x,weights,y,tasks,head,trace)),
                    torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"launch failed with CUDA error {rc}")
        return y

    samples = {}
    for key in POLICIES:
        call(key)
        trace.fill_(-1)
        outputs[key].fill_(float('nan'))
        y = call(key,1)
        torch.testing.assert_close(y,ref,rtol=1e-5,atol=.00012)
        events = trace.tolist()
        base = min(a for w,s,b,a,z in events)
        assert base > 0
        for w,s,b,a,z in events:
            assert z >= a and s >= 0 and 0 <= w < 24
        for p in range(24):
            own = [j for j,event in enumerate(events) if event[0] == p]
            if key in ('range','stripe'):
                assert own == assign([1]*len(items),24,key)[0][p]
            else:
                width = int(key[-1])
                for j in own:
                    b = j//width * width
                    assert events[j][2] == b and events[b][0] == p
            assert all(events[j][4] <= events[k][3] for j,k in zip(own,own[1:]))
        samples[key] = [[w,s,b,a-base,z-base] for w,s,b,a,z in events]
    def check():
        for y in outputs.values():
            torch.testing.assert_close(y,ref,rtol=1e-5,atol=.00012)
    return dict(count=count, tasks=items, records=samples), call, check


if __name__ == '__main__':
    launch = c.CDLL(str(Path(sys.argv[1]).resolve())).launch
    launch.argtypes = [c.c_int]*3 + [c.c_void_p]*7
    torch.manual_seed(972)
    env = device(512)
    data, cases, checks = {}, {}, []
    for name, count in CASES.items():
        data[name], job, check = run(launch, count)
        checks.append(check)
        for key in POLICIES:
            cases[name+'-'+key] = lambda job=job,key=key:job(key)
    times = measure(cases)
    for check in checks:
        check()
    for name in CASES:
        data[name]['time'] = {k:times[name+'-'+k] for k in POLICIES}
    print(json.dumps(dict(env=env, columns="worker sm first start_ns end_ns", data=data)))
