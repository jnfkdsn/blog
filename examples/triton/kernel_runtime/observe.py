"""Trace CompiledKernel loading, launch arguments, streams and graph replay."""
import argparse,importlib.util,json,os
from pathlib import Path
import torch
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton.runtime import driver
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('toolchain_example',HERE.parent/'target_toolchain/observe.py')
example=importlib.util.module_from_spec(spec);spec.loader.exec_module(example)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/kernel_runtime');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert triton.__version__=='3.8.0';os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/kernel_runtime'))
    kernel=triton.compile(ASTSource(example.affine,{'x':'*fp32','y':'*fp32','scale':'fp32','bias':'fp32','n':'i32','BLOCK':'constexpr'},constexprs={'BLOCK':256},attrs={(i,):[('tt.divisibility',16)] for i in [0,1]}),target=GPUTarget('cuda',89,32),options={'num_warps':4})
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','device':torch.cuda.get_device_name(),'after_compile':{'module_initialized':kernel.module is not None,'function_initialized':kernel.function is not None},'events':[],'checks':[]}
    utils=driver.active.utils;old_load=utils.load_binary;old_launch=utils.launch
    ids={};pointers={}
    def identity(value,table):
        if value not in table:table[value]=len(table)+1
        return table[value]
    label='first'
    def load(*a):
        result=old_load(*a);report['events'].append({'kind':'load_binary','function_id':identity(result[1],ids),'registers':result[2],'spill_words':result[3]});return result
    def launch(*a):
        actual=a[15]
        event={'kind':'launch_request','label':label,'grid':list(a[:3]),'stream_id':identity(a[3],ids),'function_id':identity(a[4],ids),'kernel_signature_bytes':list(a[14]),'python_argument_count':len(actual),'scalar_args':list(actual[2:]),'pointer_ids':[identity(t.data_ptr(),pointers) for t in actual[:2]],'scratch_is_none':[a[11] is None,a[12] is None]}
        report['events'].append(event)
        try:return old_launch(*a)
        except Exception as e:event['error']=str(e);raise
    utils.load_binary=load;utils.launch=launch
    keep=[]
    try:
        for n,scale,bias in [(1000,2.,3.),(513,-1.,4.)]:
            label=f'n{n}';x=torch.arange(n,device='cuda',dtype=torch.float32);out=torch.full((n+16,),-777.,device='cuda');keep += [x,out]
            kernel[(triton.cdiv(n,256),1,1)](x,out,scale,bias,n,256)
            torch.cuda.synchronize();assert torch.equal(out[:n],x*scale+bias) and bool((out[n:]==-777).all())
            report['checks'].append({'label':label,'exact':True,'guard_ok':True})
        label='explicit_stream';n=1000;x=torch.arange(n,device='cuda',dtype=torch.float32);out=torch.full((n+16,),-777.,device='cuda');keep += [x,out]
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        done=torch.cuda.Event()
        with torch.cuda.stream(stream):
            kernel[(4,1,1)](x,out,3.,-2.,n,256,stream=stream.cuda_stream)
            done.record(stream)
        torch.cuda.current_stream().wait_event(done)
        assert torch.equal(out[:n],3*x-2) and bool((out[n:]==-777).all())
        report['checks'].append({'label':label,'exact':True,'guard_ok':True,'event_dependency':True})
        label='insufficient_grid';out.fill_(-777.)
        kernel[(1,1,1)](x,out,2.,3.,n,256);torch.cuda.synchronize()
        assert torch.equal(out[:256],2*x[:256]+3) and bool((out[256:]==-777).all())
        report['checks'].append({'label':label,'written_elements':256,'unwritten_valid_elements':744})
        label='cpu_pointer';cpu=torch.ones(1)
        try:kernel[(1,1,1)](cpu,out,2.,3.,1,256)
        except ValueError as e:report['cpu_pointer_error']=str(e)
        else:raise AssertionError('CPU pointer should be rejected')
        # Capture once; graph replay is submitted through PyTorch, not this Python launcher.
        label='capture';xg=torch.arange(1000,device='cuda',dtype=torch.float32);yg=torch.empty_like(xg);keep += [xg,yg]
        capture_stream=torch.cuda.Stream();capture_stream.wait_stream(torch.cuda.current_stream());g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=capture_stream):
            kernel[(4,1,1)](xg,yg,2.,3.,1000,256)
        before=len(report['events'])
        for add in [0,5,9]:
            xg.copy_(torch.arange(1000,device='cuda',dtype=torch.float32)+add)
            g.replay();torch.cuda.synchronize();assert torch.equal(yg,2*xg+3)
            report['checks'].append({'label':f'replay{add}','exact':True})
        report['graph_replay']={'count':3,'additional_python_launcher_events':len(report['events'])-before,'fixed_pointers':True}
        report['metadata']={'num_warps':kernel.metadata.num_warps,'shared':kernel.metadata.shared,'global_scratch':kernel.metadata.global_scratch_size,'profile_scratch':kernel.metadata.profile_scratch_size}
        (args.out/'kernel.ptx').write_text(kernel.asm['ptx']);(args.out/'kernel.llir').write_text(kernel.asm['llir'])
    finally:
        utils.load_binary=old_load;utils.launch=old_launch
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
