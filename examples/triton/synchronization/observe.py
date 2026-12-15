"""Native Membar decisions, full sm_89 lowering and optional GPU value checks."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
BLOG = HERE.parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt', type=Path, default=BLOG.parent / 'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    ap.add_argument('--out', type=Path, default=BLOG / 'examples/triton/results/synchronization')
    ap.add_argument('--input', type=Path, default=HERE / 'input.mlir')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--separate-with', choices=['load', 'arithmetic'], default='load')
    args = ap.parse_args()
    os.environ.setdefault('TRITON_CACHE_DIR', str(BLOG / 'examples/triton/.cache/synchronization'))
    import triton
    from triton.backends.compiler import GPUTarget
    assert triton.__version__ == '3.8.0'
    source = args.input.read_text()
    loadline = next(s for s in source.splitlines() if '%u = ' in s)
    storeline = next(s for s in source.splitlines() if 'ttg.local_store' in s)
    oldload = next(s for s in source.splitlines() if '%v = tt.load' in s)
    alloc = next(s for s in source.splitlines() if '%shared = ' in s)
    async_alloc = '    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #s, #smem, mutable>\n'
    async_alloc += '    %token = ttg.async_copy_global_to_local %ptr, %shared mask %mask other %zero : tensor<128x!tt.ptr<f32>, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>\n'
    async_alloc += '    ttg.async_commit_group\n    ttg.async_wait {num = 0 : i32}'
    asynchronous = source.replace(oldload+'\n','').replace(alloc,async_alloc)
    separator = oldload if args.separate_with == 'load' else '    %unused_sum = arith.addi %n, %n : i32'
    cases = {
        'raw_war': source,
        'read_read': source.replace(storeline+'\n',''),
        'existing_barrier': source.replace(loadline,'    ttg.barrier local\n'+loadline),
        'async_wait': asynchronous,
        'adjacent_waits': asynchronous.replace('    ttg.async_wait {num = 0 : i32}', '    ttg.async_wait {num = 1 : i32}\n    ttg.async_wait {num = 0 : i32}'),
        'separated_waits': asynchronous.replace('    ttg.async_wait {num = 0 : i32}', '    ttg.async_wait {num = 1 : i32}\n'+separator+'\n    ttg.async_wait {num = 0 : i32}'),
    }
    report = {'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'wait_separator':args.separate_with,'cases':{}}
    for name, source in cases.items():
        folder = args.out / name; folder.mkdir(parents=True,exist_ok=True)
        before = folder / 'before.mlir'; before.write_text(source)
        proc = subprocess.run([str(args.opt.resolve()),str(before.resolve()),'--allocate-shared-memory-nv=compute-capability=89 ptx-version=88','--test-print-membar'],text=True,capture_output=True,check=True)
        (folder/'after.mlir').write_text(proc.stdout)
        ttgir = folder/'input.ttgir'; ttgir.write_text(proc.stdout)
        kernel = triton.compile(str(ttgir),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':1})
        for ext in ['llir','ptx']:(folder/f'kernel.{ext}').write_text(kernel.asm[ext])
        selected=[line.strip() for line in kernel.asm['ptx'].splitlines() if any(t in line for t in ['st.shared','ld.shared','bar.sync','cp.async'])]
        (folder/'instructions.txt').write_text('\n'.join(selected)+'\n')
        tests=[]
        if args.check:
            import torch
            for n in [1,17,128,129,257]:
                x=torch.arange(n,device='cuda',dtype=torch.float32)*0.25-53
                a=torch.full((n+16,),-999.,device='cuda');b=torch.full_like(a,-999.)
                kernel[(triton.cdiv(n,128),1,1)](x,a,b,n)
                torch.cuda.synchronize()
                assert torch.equal(a[:n],x)
                assert torch.equal(b[:n],x if name=='read_read' else torch.full_like(x,7.))
                assert torch.all(a[n:]==-999).item() and torch.all(b[n:]==-999).item()
                tests.append({'n':n,'old':True,'new':True,'guards':True})
        report['cases'][name]={'ttgir_barriers':proc.stdout.count('ttg.barrier local'),'ptx_barriers':kernel.asm['ptx'].count('bar.sync'),'shared_bytes':kernel.metadata.shared,'gpu_tests':tests}
        print(name,report['cases'][name])
    if args.check:report['device']=torch.cuda.get_device_name()
    loop = subprocess.run([str(args.opt.resolve()), str(HERE / 'loop.mlir'), '--test-print-membar'], text=True, capture_output=True, check=True)
    (args.out/'loop_after.mlir').write_text(loop.stdout)
    report['loop_static_barriers'] = loop.stdout.count('ttg.barrier local')
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
