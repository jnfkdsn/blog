"""Actual Autotuner candidate timing/cache and controlled mutable-output hooks."""
import argparse,json,os,statistics
from pathlib import Path
import triton
import triton.language as tl
from triton.runtime.autotuner import Autotuner
HERE=Path(__file__).resolve().parent

@triton.jit
def row_sum(x,y,M:tl.constexpr,N:tl.constexpr,SX:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,BLOCK)
    value=tl.load(x+row*N*SX+j*SX,j<N,other=0)
    tl.store(y+row,tl.sum(value.to(tl.float32),0))

@triton.jit
def accumulate(x,y,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.arange(0,BLOCK)
    v=tl.load(x+i,i<N,other=0)
    tl.atomic_add(y,tl.sum(v,0))

class ObservedTuner(Autotuner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.events=[]
    def _bench(self,*args,config,**kwargs):
        result=super()._bench(*args,config=config,**kwargs)
        self.events.append({'config':config.all_kwargs(),'times_ms':result})
        return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/autotuning');ap.add_argument('--omit-m',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/autotuning'))
    import torch
    from triton.testing import do_bench_cudagraph
    assert triton.__version__=='3.8.0'
    configs=[triton.Config({},num_warps=w,num_stages=1) for w in [1,4,8]]
    def bench(fn,quantiles):return do_bench_cudagraph(fn,rep=30,quantiles=quantiles)
    key=['N','SX'] if args.omit_m else ['M','N','SX']
    tuner=ObservedTuner(row_sum,row_sum.arg_names,configs,key=key,reset_to_zero=None,restore_value=None,do_bench=bench)
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','device':torch.cuda.get_device_name(),'key':key,'calls':[],'candidate_checks':[],'state_probes':[],'stable_timing':{},'precompiled_before_search':True}
    base=None;torch.manual_seed(91)
    for label,m,n,sx,dtype in [('initial',512,4096,1,torch.float32),('new_values',512,4096,1,torch.float32),('fewer_rows',4,4096,1,torch.float32),('tail',512,65,1,torch.float32),('strided',512,65,2,torch.float32),('fp16',512,65,2,torch.float16)]:
        storage=torch.randint(-2,3,(m,n*sx),device='cuda').to(dtype);x=storage[:,::sx];out=torch.full((m+8,),-777.,device='cuda');ref=x.double().sum(1);block=triton.next_power_of_2(n)
        for cfg in configs:
            ker=row_sum[(m,)](x,out,m,n,sx,block,**cfg.all_kwargs());torch.cuda.synchronize();torch.testing.assert_close(out[:m].double(),ref,atol=0,rtol=0);assert bool((out[m:]==-777).all())
            report['candidate_checks'].append({'label':label,'warps':cfg.num_warps,'exact':True,'registers':ker.n_regs,'shared':ker.metadata.shared})
            if label=='initial':
                dest=args.out/f'warp{cfg.num_warps}';dest.mkdir(exist_ok=True)
                for ext in ['ttgir','ptx']:(dest/f'kernel.{ext}').write_text(ker.asm[ext])
        before=len(tuner.events);ker=tuner[(m,)](x,out,m,n,sx,block);torch.cuda.synchronize();torch.testing.assert_close(out[:m].double(),ref,atol=0,rtol=0)
        report['calls'].append({'label':label,'shape':[m,n],'stride':sx,'dtype':str(dtype),'benchmark_calls':len(tuner.events)-before,'new_benchmarks':tuner.events[before:],'best_config':tuner.best_config.all_kwargs(),'cache_entries':len(tuner.cache),'exact':True})
        if label=='initial':base=(x,out,m,n,sx,block)
    report['cache_keys']=[list(k) for k in tuner.cache]
    # Deliberately insufficient BLOCK: a shape-valid launch can still compute a wrong answer.
    x=torch.ones((1,65),device='cuda');y=torch.empty((1,),device='cuda');row_sum[(1,)](x,y,1,65,1,64);torch.cuda.synchronize()
    report['invalid_coverage']={'N':65,'BLOCK':64,'got':y.item(),'expected':65.,'rejected_by_reference':y.item()!=65.}
    # Remeasure the initial candidates in alternating order, without tuner bookkeeping.
    x,out,m,n,sx,block=base;timings={str(c.num_warps):[] for c in configs}
    for rnd in range(6):
        for cfg in configs if rnd%2==0 else configs[::-1]:
            def call(cfg=cfg):row_sum[(m,)](x,out,m,n,sx,block,**cfg.all_kwargs())
            timings[str(cfg.num_warps)].append(1000*do_bench_cudagraph(call,rep=30))
    report['stable_timing']={w:{'samples_us':ts,'median_us':statistics.median(ts)} for w,ts in timings.items()}
    # Exactly three measured calls per candidate make reset/restore behavior observable.
    def three_calls(fn,quantiles):
        times=[]
        for _ in range(3):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record();fn();end.record();end.synchronize();times.append(start.elapsed_time(end))
        return [statistics.median(times),min(times),max(times)]
    for mode in ['none','reset','restore']:
        x=torch.ones((8,),device='cuda');y=torch.tensor([100. if mode=='restore' else 0.],device='cuda')
        cs=[triton.Config({'BLOCK':32},num_warps=w) for w in [1,4]]
        for c in cs:accumulate.warmup(x,y,8,grid=(1,),**c.all_kwargs())
        t=ObservedTuner(accumulate,accumulate.arg_names,cs,key=['N'],reset_to_zero=['y'] if mode=='reset' else None,restore_value=['y'] if mode=='restore' else None,do_bench=three_calls)
        t[(1,)](x,y,8);first=y.item();before=len(t.events);t[(1,)](x,y,8);second=y.item()
        expected={'none':(56,64),'reset':(8,16),'restore':(108,116)}[mode];assert (first,second)==expected
        report['state_probes'].append({'mode':mode,'bench_candidates':before,'benchmark_invocations_per_candidate':3,'first_result':first,'cache_hit_result':second,'cache_hit_benchmarks':len(t.events)-before,'exact':True})
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
