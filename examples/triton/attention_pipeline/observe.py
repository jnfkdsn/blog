"""Online matrix Attention and a materialized three-kernel comparison."""
import argparse
import importlib.util
import json
import math
import os
import re
import statistics
from pathlib import Path

import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('gemm_helpers', HERE.parent / 'gemm_pipeline/observe.py')
gemm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gemm)


@triton.jit
def attention(q, k, v, out, S: tl.constexpr, D: tl.constexpr,
              BQ: tl.constexpr, BK: tl.constexpr, CAUSAL: tl.constexpr):
    rows = tl.program_id(0) * BQ + tl.arange(0, BQ)
    cols = tl.arange(0, BK)
    d = tl.arange(0, D)
    qv = tl.load(q + rows[:, None] * D + d[None, :], rows[:, None] < S, other=0)
    maximum = tl.full((BQ,), -float('inf'), tl.float32)
    total = tl.full((BQ,), 0, tl.float32)
    acc = tl.full((BQ, D), 0, tl.float32)
    end = S
    if CAUSAL:
        end = tl.minimum(S, (tl.program_id(0) + 1) * BQ)
    for start in range(0, end, BK):
        keys = start + cols
        kv = tl.load(k + d[:, None] + keys[None, :] * D, keys[None, :] < S, other=0)
        score = tl.dot(qv, kv) * (1.4426950408889634 / math.sqrt(D))
        valid = keys[None, :] < S
        if CAUSAL:
            valid = valid & (keys[None, :] <= rows[:, None])
        score = tl.where(valid, score, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp2(maximum - new_max)
        p = tl.exp2(score - new_max[:, None])
        vv = tl.load(v + keys[:, None] * D + d[None, :], keys[:, None] < S, other=0)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), vv, acc)
        total = total * alpha + tl.sum(p, 1)
        maximum = new_max
    result = acc / total[:, None]
    tl.store(out + rows[:, None] * D + d[None, :], result, rows[:, None] < S)


@triton.jit
def materialize_scores(q, k, score, S: tl.constexpr, D: tl.constexpr, CAUSAL: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 32 + tl.arange(0, 32)
    d = tl.arange(0, D)
    qv = tl.load(q + rows[:, None] * D + d[None, :], rows[:, None] < S, other=0)
    kv = tl.load(k + d[:, None] + cols[None, :] * D, cols[None, :] < S, other=0)
    value = tl.dot(qv, kv) * (1.0 / math.sqrt(D))
    if CAUSAL:
        value = tl.where(cols[None, :] <= rows[:, None], value, -float('inf'))
    tl.store(score + rows[:, None] * S + cols[None, :], value,
             (rows[:, None] < S) & (cols[None, :] < S))


@triton.jit
def materialize_probabilities(score, p, S: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BS)
    x = tl.load(score + row * S + col, col < S, other=-float('inf'))
    e = tl.exp2((x - tl.max(x, 0)) * 1.4426950408889634)
    value = e / tl.sum(e, 0)
    tl.store(p + row * S + col, value.to(tl.float16), col < S)


CONFIGS = {'q16_k32': (16, 32), 'q32_k32': (32, 32), 'q16_k64': (16, 64)}


def compile_online(s, d, causal, cfg):
    bq, bk = cfg
    sig = {'q': '*fp16', 'k': '*fp16', 'v': '*fp16', 'out': '*fp32',
           **{n: 'constexpr' for n in ['S', 'D', 'BQ', 'BK', 'CAUSAL']}}
    return triton.compile(ASTSource(attention, sig,
        constexprs={'S': s, 'D': d, 'BQ': bq, 'BK': bk, 'CAUSAL': causal},
        attrs={(i,): [('tt.divisibility', 16)] for i in range(4)}),
        target=GPUTarget('cuda', 89, 32), options={'num_warps': 4, 'num_stages': 3})


def reference(q, k, v, causal):
    import torch
    s, d = q.shape
    scores = (q.double() @ k.double().T) / math.sqrt(d)
    if causal:
        mask = torch.arange(s, device=q.device)[:, None] < torch.arange(s, device=q.device)[None, :]
        scores = scores.masked_fill(mask, -float('inf'))
    return torch.softmax(scores, dim=1) @ v.double()


def compare(out, ref):
    import torch
    assert bool(torch.isfinite(out).all())
    torch.testing.assert_close(out.double(), ref, atol=0.002, rtol=0.01)
    return float((out.double()-ref).abs().max())


def compile_staged(s, d, causal):
    common = {'target': GPUTarget('cuda', 89, 32), 'options': {'num_warps': 4, 'num_stages': 3}}
    score = triton.compile(ASTSource(materialize_scores,
        {'q': '*fp16', 'k': '*fp16', 'score': '*fp32', 'S': 'constexpr', 'D': 'constexpr', 'CAUSAL': 'constexpr'},
        constexprs={'S': s, 'D': d, 'CAUSAL': causal},
        attrs={(i,): [('tt.divisibility', 16)] for i in range(3)}), **common)
    probability = triton.compile(ASTSource(materialize_probabilities,
        {'score': '*fp32', 'p': '*fp16', 'S': 'constexpr', 'BS': 'constexpr'},
        constexprs={'S': s, 'BS': triton.next_power_of_2(s)},
        attrs={(i,): [('tt.divisibility', 16)] for i in range(2)}), **common)
    pv = gemm.compile_kernel((s, d, s), (16, 64, 3, 0, False))
    return score, probability, pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--triton-opt', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=HERE.parent/'results/attention_pipeline')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    args = ap.parse_args()
    assert triton.__version__ == '3.8.0'
    if args.bench and not args.check:
        ap.error('--bench requires --check')
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR', str(HERE.parent/'.cache/attention_pipeline'))
    report = {'triton': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'gpu': args.check, 'cases': {}, 'bench': None}
    if args.check:
        import torch
        report['device'] = torch.cuda.get_device_name()
    for name in args.configs:
        cfg = CONFIGS[name]
        kernel = compile_online(128, 32, False, cfg)
        gemm.snapshot(kernel, args.out/name, args.triton_opt)
        row = {'BQ': cfg[0], 'BK': cfg[1], 'compile_shape': [128,32],
               'mma_static': len(re.findall(r'mma.sync',kernel.asm['ptx'])),
               'cp_async_static': len(re.findall(r'cp.async.c[ag]',kernel.asm['ptx'])), 'tests': []}
        if args.check:
            for s in [1, 7, 33, 65, 128]:
                for d in [32, 64]:
                    for causal in [False, True]:
                        tested = compile_online(s, d, causal, cfg)
                        for seed in [11, 31]:
                            torch.manual_seed(seed)
                            q,k,v=[torch.randn((s,d),device='cuda').half() for _ in range(3)]
                            out=torch.full((s*d+16,),-777.,device='cuda')
                            tested[(triton.cdiv(s,cfg[0]),1,1)](q,k,v,out)
                            torch.cuda.synchronize()
                            error=compare(out[:s*d].reshape(s,d),reference(q,k,v,causal))
                            assert bool((out[s*d:]==-777).all())
                            row['tests'].append({'S':s,'D':d,'causal':causal,'seed':seed,'scale':1,
                                                 'max_abs_error':error,'guard_ok':True,'finite':True})
            for causal in [False,True]:
                torch.manual_seed(47);s=65;d=32
                q,k,v=[torch.randn((s,d),device='cuda').half() for _ in range(3)]
                q*=4;k*=4
                out=torch.empty((s,d),device='cuda')
                tested=compile_online(s,d,causal,cfg)
                tested[(triton.cdiv(s,cfg[0]),1,1)](q,k,v,out)
                torch.cuda.synchronize()
                error=compare(out,reference(q,k,v,causal))
                row['tests'].append({'S':s,'D':d,'causal':causal,'seed':47,'scale':4,'max_abs_error':error,'finite':True})
            row.update(gemm.regs.resources(kernel))
        report['cases'][name]=row
        print(name,len(row['tests']),row['mma_static'],row['cp_async_static'],flush=True)
    if args.bench:
        from triton.testing import do_bench_cudagraph
        s=1024;d=64;causal=False
        torch.manual_seed(37);q,k,v=[torch.randn((s,d),device='cuda').half() for _ in range(3)]
        ref=reference(q,k,v,causal)
        funcs={};measurements={}
        for name in args.configs:
            cfg=CONFIGS[name];ker=compile_online(s,d,causal,cfg);out=torch.empty((s,d),device='cuda')
            def launch(ker=ker,out=out,cfg=cfg):
                ker[(triton.cdiv(s,cfg[0]),1,1)](q,k,v,out)
            launch();torch.cuda.synchronize();error=compare(out,ref)
            funcs[name]=launch
            measurements[name]={'samples_ms':[],'max_abs_error':error,'intermediate_global_bytes':0,
                                **gemm.regs.resources(ker)}
            gemm.snapshot(ker,args.out/'bench'/name)
        ks,kp,kv=compile_staged(s,d,causal)
        scores=torch.empty((s,s),device='cuda');prob=torch.empty((s,s),device='cuda',dtype=torch.float16)
        output=torch.empty((s,d),device='cuda');bias=torch.zeros((d,),device='cuda')
        def staged():
            ks[(triton.cdiv(s,16),triton.cdiv(s,32),1)](q,k,scores)
            kp[(s,1,1)](scores,prob)
            kv[(triton.cdiv(s,16),triton.cdiv(d,64),1)](prob,v,bias,output)
        staged();torch.cuda.synchronize();error=compare(output,ref)
        funcs['materialized']=staged
        measurements['materialized']={'samples_ms':[],'max_abs_error':error,
                                      'intermediate_global_bytes':6*s*s,'kernel_calls':3}
        for name,ker in [('scores',ks),('probabilities',kp),('pv',kv)]:
            gemm.snapshot(ker,args.out/'bench/materialized'/name)
        for fn in funcs.values():do_bench_cudagraph(fn,rep=40)
        names=list(funcs)
        for round_id in range(6):
            for name in (names if round_id%2==0 else list(reversed(names))):
                measurements[name]['samples_ms'].append(do_bench_cudagraph(funcs[name],rep=40))
        for row in measurements.values():row['median_ms']=statistics.median(row['samples_ms'])
        report['bench']={'S':s,'D':d,'causal':causal,
                         'method':'CUDA Graph device sequence, rep40ms, six alternating-order rounds; inputs reused',
                         'cases':measurements}
        print(json.dumps(report['bench'],indent=2),flush=True)
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
