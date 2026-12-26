"""FP16 X/W, FP32 Y. A candidate includes its reduction. Run train before test."""
import ctypes as ct
import json
import math
from pathlib import Path
import sys
import tempfile

import triton
from common import ROOT, torch, save, med, events, single
import choose
from multiply import Product

# (M,N,K). Match the closest training M in the SAME family before measuring.
TRAIN = [(m,4096,2048) for m in (1,16,64,128)] + [(1,256,32768)]
TEST = [(23,4096,2048),(79,4096,2048),(7,256,32768)]
LIMIT = 4 << 20
CALLS = 12
ptr, i = ct.c_void_p,ct.c_int
cut = ct.CDLL(str(ROOT/'cutlass.so'))
cut.launch.argtypes = [i, ptr, ptr, ptr, i, i, i, ptr]
cut.storage_bytes.argtypes = [i]


def inspect(fn):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'one.json'
        prof.export_chrome_trace(str(path))
        trace = json.loads(path.read_text())['traceEvents']
    keys = ['grid','block','registers per thread','shared memory']
    def reduced(e):
        return [e['name'][:106]] + [e['args'].get(k) for k in keys]
    return [reduced(e) for e in sorted(trace,key=lambda x:x.get('ts',0)) if e.get('cat')=='kernel']


def compare(shape, profiler=None):
    m,n,k = shape
    torch.manual_seed(1601 + m + n)
    stream = torch.cuda.current_stream()
    handle = stream.cuda_stream
    x = (torch.randn((m,k),device='cuda')*.125).half()
    w = (torch.randn((n,k),device='cuda')*.125).half()
    y = torch.empty((m,n),device='cuda',dtype=torch.float32)
    space = torch.empty(LIMIT,device='cuda',dtype=torch.uint8)
    assert all(t.data_ptr()%256==0 for t in [x,w,y,space])
    ref = (x.double() @ w.double().T).float()
    # All candidates use these same input and output addresses. Keep graph arguments alive.
    work, plans, meta, funcs = {}, [], {}, {}
    tiles = math.ceil(m/32)*(n//32)
    for op,parts in [('one',1),('two',1),('split',2),('split',8),('stream',73)]:
        slots = tiles*parts if op=='split' else tiles+parts-1 if op=='stream' else 0
        if slots*4096 > LIMIT:
            continue
        scratch = space[:slots*4096].view(torch.float32).view(slots,1024)
        f = Product(op,x,w,parts,out=y,scratch=scratch)
        key = op if parts==1 else f'{op}{parts}'
        work[key] = f.tmp.numel()*4
        assert work[key] == slots*4096
        funcs[key] = f

    def templated(t):
        rc = cut.launch(t,x.data_ptr(),w.data_ptr(),y.data_ptr(),m,n,k,handle)
        if rc: raise RuntimeError(('CUTLASS',rc))
    for t in (64,128):
        funcs[f'cut{t}'] = lambda t=t:templated(t)
        work[f'cut{t}'] = 0
    grid = (math.ceil(m/32)*(n//64),)
    for g in (1,8):
        funcs[f'g{g}'] = lambda g=g:choose.groups[grid](x,w,y,m,n,k,32,64,32,g,
                                                        num_warps=4,num_stages=3)
        work[f'g{g}'] = 0

    def library(p,idx,cap):
        rc = choose.lib.call_lt(p,idx,x.data_ptr(),w.data_ptr(),y.data_ptr(),
                                space.data_ptr() if cap else None,handle,1)
        if rc: raise RuntimeError(('cuBLASLt',rc))
    graphs, error = {}, {}
    try:
        for cap in (0,LIMIT):
            p = choose.lib.new_plan()
            plans.append(p)
            count = choose.lib.init_lt(p,m,n,k,cap)
            assert count>0
            for idx in range(min(count,4 if cap else 1)):
                row = (i*8)()
                assert choose.lib.info_lt(p,idx,row)==0
                key = f'lt{cap>>20}.{idx}'
                meta[key] = list(row)
                work[key] = row[-1]
                funcs[key] = lambda p=p,j=idx,c=cap:library(p,j,c)
        assert max(work.values())<=LIMIT
        for name,fn in funcs.items():
            y.fill_(torch.nan)
            fn()
            error[name] = (y-ref).abs().max().item()
            assert error[name]<.001,(name,error[name])
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                for _ in range(CALLS):
                    fn()
            graphs[name] = g
            # A captured but empty graph must not inherit the previous answer.
            y.fill_(torch.nan)
            g.replay()
            assert (y-ref).abs().max().item()<.001,name
        if profiler:
            g = graphs[profiler]
            g.replay()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            g.replay()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            return
        rows = events({key:single(g.replay) for key,g in graphs.items()},repeat=4,rounds=15)
        rows = {key:[round(t/CALLS,4) for t in ts] for key,ts in rows.items()}
        evidence = {}
        for name,g in graphs.items():
            launches = inspect(g.replay)
            period,rem = divmod(len(launches),CALLS)
            assert not rem and period and launches == launches[:period]*CALLS,(name,len(launches))
            evidence[name] = launches[:period]
        print(shape, med(rows),flush=True)
        return dict(shape=shape, max_abs=error, bytes=work, config=meta, graphs=evidence,
                    samples_us=rows)
    finally:
        torch.cuda.synchronize()
        graphs.clear()
        for p in plans:
            choose.lib.free_plan(p)


def freeze(rows):
    picks = []
    for m,n,k in TEST:
        train = min((t for t in rows if t['shape'][1:]==[n,k]),
                    key=lambda t:abs(m-t['shape'][0]))
        candidates = med(train['samples_us'])
        picks.append(dict(shape=[m,n,k], source=train['shape'], pick=min(candidates,key=candidates.get)))
    return picks


@torch.inference_mode()
def main(mode):
    torch.cuda.set_stream(torch.cuda.Stream())
    if mode=='profile':
        compare((int(sys.argv[2]),4096,2048),sys.argv[3])
        return
    fn = ROOT/'selection.json'
    if mode=='test':
        chosen = json.loads(fn.read_text())['picks']
        assert [tuple(p['shape']) for p in chosen]==TEST
    rows = [compare(s) for s in (TRAIN if mode=='train' else TEST)]
    if mode=='train':
        chosen = freeze([dict(row,shape=list(row['shape'])) for row in rows])
        save('selection',picks=chosen)
    print(chosen)
    save('contest_'+mode, rows=rows, picks=chosen, graphs_per_sample=4,calls_per_graph=CALLS,
         limit=LIMIT,cutlass=cut.cutlass_version(),lt=choose.lib.version_lt(),triton=triton.__version__,
         storage=[cut.storage_bytes(t) for t in (64,128)])


if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] not in ('train','test','profile'):
        raise SystemExit('usage: python contest.py train | test | profile ROWS CANDIDATE')
    main(sys.argv[1])
