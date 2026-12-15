"""Complete MoE: correctness, graph replay with changed routing, stage/full timing."""
import argparse
import json
from pathlib import Path
import torch
import triton
from moe import make_weights,grouped_reference
from layer import MoELayer,stage_reference
from dispatch_kernels import Dispatch
from grouped import activate
from bench import alternating
from observe_indirect import save_kernel


def make(t,d,f,e,k,seed,bias=False):
    torch.manual_seed(seed)
    x=torch.randn(t,d,device='cuda',dtype=torch.float16)
    router=torch.randn(d,e,device='cuda',dtype=torch.float32)/d**.5
    g,u,w=make_weights(e,d,f,device='cuda',dtype=torch.float16,seed=seed+1)
    bb=torch.zeros(e,device='cuda'); bb[:k]=10 if bias else 0
    return x,router,g,u,w,bb


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/layer')
    p.add_argument('--no-timing',action='store_true');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    report=dict(torch=torch.__version__,triton=triton.__version__,device=torch.cuda.get_device_name(0),checks=[],benchmarks=[])
    with torch.no_grad():
        for t,d,f,e,k in [(0,16,32,4,2),(1,37,48,5,3),(17,64,96,4,2),(33,128,256,8,2)]:
            x,r,g,u,w,bias=make(t,d,f,e,k,101+t)
            layer=MoELayer(t,r,g,u,w,k,bias=bias)
            a=layer(x).clone();b=layer(x,indirect=True).clone()
            torch.testing.assert_close(a,b,atol=.002,rtol=.008)
            if t:
                ref=stage_reference(x,layer.ids,layer.weights,g,u,w)
                fp32=grouped_reference(x.float(),layer.ids,layer.weights,g.float(),u.float(),w.float())
                torch.testing.assert_close(a,ref,atol=.003,rtol=.01)
                torch.testing.assert_close(a.float(),fp32,atol=.006,rtol=.02)
                error=(a.float()-ref.float()).abs().max().item();high=(a.float()-fp32).abs().max().item()
            else: error=high=0
            report['checks'].append(dict(t=t,d=d,f=f,e=e,k=k,max_stage_error=error,max_fp32_error=high,
                                         packed_vs_indirect=(a-b).abs().max().item() if t else 0))
            print(f'checked T={t}, D={d}, F={f}',flush=True)
        # Captured graph reroutes a changed input at the same address.
        x,r,g,u,w,bias=make(33,64,96,4,2,201)
        layer=MoELayer(33,r,g,u,w,2,bias=bias)
        for _ in range(3): layer(x,True)
        torch.cuda.synchronize(); graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): layer(x,True)
        old_ids=layer.ids.clone()
        x.copy_(-x)
        graph.replay(); torch.cuda.synchronize()
        reference=stage_reference(x,layer.ids,layer.weights,g,u,w)
        torch.testing.assert_close(layer.state.output,reference,atol=.003,rtol=.01)
        report['graph_changed_input']=dict(changed_assignments=int((old_ids!=layer.ids).sum()),
                                           total_assignments=old_ids.numel(),max_error=(layer.state.output-reference).abs().max().item())
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if not args.no_timing:
            for t,skew in [(16,False),(256,False),(256,True),(1024,False)]:
                print(f'benchmark T={t}, skew={skew}',flush=True)
                d,f,e,k=128,256,8,2
                x,r,g,u,w,bias=make(t,d,f,e,k,301+t,skew)
                packed=MoELayer(t,r,g,u,w,k,bias=bias)
                direct=MoELayer(t,r,g,u,w,k,bias=bias)
                aa=packed(x).clone();bb=direct(x,True).clone()
                torch.testing.assert_close(aa,bb,atol=.002,rtol=.008)
                ref=stage_reference(x,packed.ids,packed.weights,g,u,w)
                torch.testing.assert_close(aa,ref,atol=.003,rtol=.01)
                # Initial route and all producer buffers are ready before isolated phase timing.
                counts=packed.state.counts.cpu().tolist()
                whole=alternating({'packed':lambda:packed(x),'indirect':lambda:direct(x,True)},
                                  repeats=20,iterations_per_replay=8)
                metadata=Dispatch(t,d,k,e,dtype=x.dtype)
                phases={
                    'router':lambda:packed.routing(x),
                    'metadata':lambda:metadata.metadata(packed.ids),
                    'pack':lambda:packed.state.pack(x),
                    'gate_up_packed':lambda:packed.projection(x,False),
                    'gate_up_indirect':lambda:direct.projection(x,True),
                    'activation':lambda:activate(packed.h,packed.z),
                    'down':lambda:packed.down_projection(),
                    'combine':lambda:packed.state.combine(packed.expert_out,packed.weights)}
                phase=alternating(phases,repeats=20,iterations_per_replay=8)
                # Phase producers and consumers get restored by a complete execution.
                checked=packed(x).clone()
                torch.testing.assert_close(checked,stage_reference(x,packed.ids,packed.weights,g,u,w),atol=.003,rtol=.01)
                if t==256 and not skew:
                    save_kernel(packed.projection(x,False),args.output/'packed_projection',None)
                    save_kernel(direct.projection(x,True),args.output/'indirect_projection',None)
                report['benchmarks'].append(dict(t=t,d=d,f=f,e=e,k=k,skew_bias=skew,counts=counts,
                    bytes_avoided_pack=2*t*k*d*2,whole=whole,phases=phase,
                    whole_scope='includes FP32 router, topk, softmax, counts, prefix, permutation, optional pack, two GEMMs, activation, combine',
                    excludes='weight loading, tensor allocation, JIT, capture, host submission latency; fixed input/cache reuse'))
                (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
                print(whole['medians'],flush=True)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(checks=report['checks'],graph=report['graph_changed_input'],
                         timing=[dict(t=b['t'],skew=b['skew_bias'],counts=b['counts'],whole=b['whole']['medians'],
                                      phases=b['phases']['medians']) for b in report['benchmarks']]),indent=2))


if __name__=='__main__':main()
