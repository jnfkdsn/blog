"""Complete single-GPU inference MoE layer with dynamic routing and static storage."""
import torch
from dispatch_kernels import Dispatch
from grouped import launch,activate


class MoELayer:
    def __init__(self,t,router,gate,up,down,k=2,workers=24,bm=16,bn=32,bk=32,bias=None):
        e,d,f=gate.shape
        assert router.shape==(d,e) and up.shape==gate.shape and down.shape==(e,f,d)
        assert 1<=k<=e
        self.t,self.d,self.f,self.e,self.k=t,d,f,e,k
        self.router=router.float().contiguous()
        self.bias=torch.zeros(e,device=router.device) if bias is None else bias.float().contiguous()
        self.wgu=torch.cat((gate,up),dim=2).contiguous()
        self.wd=down.contiguous()
        self.state=Dispatch(t,d,k,e,device=gate.device,dtype=gate.dtype)
        self.logits=torch.empty(t,e,device=gate.device,dtype=torch.float32)
        self.selected=torch.empty(t,k,device=gate.device,dtype=torch.float32)
        self.ids=torch.empty(t,k,device=gate.device,dtype=torch.int64)
        self.weights=torch.empty_like(self.selected)
        self.h=torch.empty(t*k,2*f,device=gate.device,dtype=gate.dtype)
        self.z=torch.empty(t*k,f,device=gate.device,dtype=gate.dtype)
        self.expert_out=torch.empty(t*k,d,device=gate.device,dtype=gate.dtype)
        self.options=dict(workers=workers,bm=bm,bn=bn,bk=bk)

    def routing(self,x):
        torch.mm(x.float(),self.router,out=self.logits)
        torch.add(self.logits,self.bias,out=self.logits)
        torch.topk(self.logits,self.k,dim=-1,out=(self.selected,self.ids))
        torch.softmax(self.selected,dim=-1,out=self.weights)

    def projection(self,x,indirect):
        source=x if indirect else self.state.packed
        return launch(source,self.wgu,self.h,self.state.offsets,self.state.permutation,
                      gather=indirect,topk=self.k,**self.options)

    def down_projection(self):
        return launch(self.z,self.wd,self.expert_out,self.state.offsets,self.state.permutation,**self.options)

    def __call__(self,x,indirect=False):
        if self.t==0: return self.state.output
        self.routing(x)
        self.state.metadata(self.ids)
        if not indirect: self.state.pack(x)
        self.projection(x,indirect)
        activate(self.h,self.z)
        self.down_projection()
        return self.state.combine(self.expert_out,self.weights)


def stage_reference(x,ids,alpha,gate,up,down):
    """Match explicit FP16 intermediate rounding, accumulate combine in FP32."""
    out=torch.zeros_like(x,dtype=torch.float32)
    for e in range(gate.shape[0]):
        token,slot=torch.where(ids==e)
        h=x[token].float()@torch.cat((gate[e],up[e]),dim=1).float()
        h=h.to(x.dtype).float()
        g,u=h.chunk(2,dim=1)
        z=(torch.nn.functional.silu(g)*u).to(x.dtype)
        y=(z.float()@down[e].float()).to(x.dtype).float()
        out.index_add_(0,token,y*alpha[token,slot,None])
    return out.to(x.dtype)
