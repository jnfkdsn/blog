"""Compare native cache attributes and optional warm repeated-copy timing."""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
from labtools.memory import compile_case


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE.parent/'runs/cache_policy')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--triton-opt',type=Path,default=WORKSPACE/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    args=p.parse_args();names=['ca','cg','cs','last']
    compiled={name:compile_case(HERE/f'{name}.mlir',args.output/name,args.triton_opt) for name in names}
    if not args.gpu:return
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,9):raise RuntimeError('Use an sm_89 GPU')
    rows=[]
    for n in [256*1024,16*1024*1024]:
        x=torch.arange(n,device='cuda',dtype=torch.float32);y=torch.empty_like(x)
        for name,(kernel,_) in compiled.items():
            kernel[(n//128,1,1)](x,y,n)
            torch.testing.assert_close(x,y,rtol=0,atol=0)
            for _ in range(30):kernel[(n//128,1,1)](x,y,n)
        torch.cuda.synchronize();times={name:[] for name in names}
        for r in range(8):
            order=names[r%4:]+names[:r%4]
            for name in order:
                kernel=compiled[name][0]
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(30):kernel[(n//128,1,1)](x,y,n)
                b.record();b.synchronize();times[name].append(a.elapsed_time(b)/30)
        rows.append({'n':n,'input_MiB':n*4/2**20,'working_set_MiB':n*8/2**20,
                     'samples_ms':times,'median_ms':{k:statistics.median(v) for k,v in times.items()}})
    result={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda_build':torch.version.cuda,
            'rounds':8,'launches_per_round':30,'warmups':30,'numerical_checks':8,'results':rows,
            'scope':'Repeated copy on the same buffers; no cache flushing or hardware counters',
            'input_hashes':{n:r['input_sha256'] for n,(_,r) in compiled.items()}}
    (args.output/'gpu.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
