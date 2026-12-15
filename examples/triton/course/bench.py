"""Alternating warm GPU timings; useful bandwidth counts one input and one output."""
import argparse,json,statistics
from pathlib import Path
import torch,triton
from kernels import softmax_rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows',type=int,default=4096);p.add_argument('--cols',type=int,default=1024)
    p.add_argument('--rounds',type=int,default=5);a=p.parse_args()
    if min(a.rows,a.cols,a.rounds)<1: p.error('positive rows, cols and rounds required')
    torch.manual_seed(7);x=torch.randn((a.rows,a.cols),device='cuda');y=torch.empty_like(x)
    ref=torch.softmax(x,1);block=triton.next_power_of_2(a.cols);kernels={}
    for w in [1,4,8]:
        kernels[w]=softmax_rows[(a.rows,)](x,y,a.cols,block,num_warps=w)
        torch.testing.assert_close(y,ref,atol=2e-6,rtol=2e-5)
    times={w:[] for w in kernels}
    for r in range(a.rounds):
        for w in ([1,4,8] if r%2==0 else [8,4,1]):
            times[w].append(float(triton.testing.do_bench(lambda:softmax_rows[(a.rows,)](x,y,a.cols,block,num_warps=w),warmup=50,rep=100)))
    rows=[]
    for w,v in times.items():
        median=statistics.median(v);k=kernels[w]
        rows.append(dict(warps=w,ms=v,median_ms=median,useful_GB_s=8*a.rows*a.cols/(median*1e6),shared=k.metadata.shared,registers=k.n_regs,spills=k.n_spills))
    report=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,shape=[a.rows,a.cols],seed=7,method='alternating order, do_bench warmup50ms rep100ms',results=rows)
    out=Path(__file__).resolve().parents[1]/'runs/course';out.mkdir(parents=True,exist_ok=True)
    (out/f'bench_{a.rows}x{a.cols}.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
