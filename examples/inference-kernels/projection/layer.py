"""Capture one complete layer, then keep first-layer and final activations for later consumers."""
import json, os
from common import ROOT, torch, save, events, med, single
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM, __version__

IDS = [9707,11,1879,525,498,30,1446,374,264,1273,315,279,4776,13,576,1196,374,3954,13]
REV = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'

def get():
    net=Qwen3ForCausalLM.from_pretrained(os.environ['Q3'],local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    assert net.config.hidden_size==2048 and net.config.head_dim==128
    assert net.lm_head.weight.data_ptr()==net.model.embed_tokens.weight.data_ptr()
    x=net.model.embed_tokens(torch.tensor([IDS],device='cuda'))
    cos,sin=net.model.rotary_emb(x,torch.arange(len(IDS),device='cuda')[None])
    return net,x,cos,sin

def collect(run):
    from torch.profiler import profile
    run()
    torch.cuda.synchronize()
    with profile(record_shapes=True) as prof:
        _=run()
        torch.cuda.synchronize()
    path=ROOT/'layer.trace.json'
    prof.export_chrome_trace(str(path))
    return decode(path)

def decode(path):
    data=json.loads(path.read_text())['traceEvents']
    ops={a['args']['External id']:a for a in data if a.get('cat')=='cpu_op'
         and 'External id' in a.get('args',{})}
    spans=[a for a in data if a.get('cat')=='user_annotation']
    rows=[]
    for a in sorted((a for a in data if a.get('cat') in ['kernel','gpu_memset','gpu_memcpy']),
                    key=lambda a:a['ts']):
        z=a['args']
        op=ops.get(z.get('External id'),{})
        label=next((b['name'] for b in spans if b['ts']<=op.get('ts',-1)<b['ts']+b['dur']),'')
        rows.append(dict(id=len(rows),start=a['ts'],us=a['dur'],name=a['name'],tag=label,
                         op=op.get('name'),dims=op.get('args',{}).get('Input Dims'),
                         external_id=z.get('External id'),correlation=z.get('correlation'),stream=z.get('stream'),grid=z.get('grid')))
    assert len({r['tag'] for r in rows if r['op']=='aten::mm' and r['tag']})==7
    start=rows[0]['start']
    for r in rows:
        r['start']=round(r['start']-start,3)
    return rows

@torch.inference_mode()
def main():
    net,x,cos,sin=get()
    layer=net.model.layers[0]
    a=layer.self_attn
    actual={}
    def observe(_,args,kwargs,output):
        actual.update(args=args,kwargs=kwargs,y=output)
    hook=layer.register_forward_hook(observe,with_kwargs=True)
    net.model(input_ids=torch.tensor([IDS],device='cuda'),use_cache=False)
    hook.remove()
    assert torch.equal(actual['args'][0],x)
    def forward():
        return layer(*actual['args'],**actual['kwargs'])
    handles=[]
    for name,mod in layer.named_modules():
        if not isinstance(mod,torch.nn.Linear):
            continue
        def enter(_,inputs,n=name):
            markers.append(torch.profiler.record_function(n))
            markers[-1].__enter__()
        def exit_span(*_):
            markers.pop().__exit__(None,None,None)
        handles.extend([mod.register_forward_pre_hook(enter),mod.register_forward_hook(exit_span)])
    markers=[]
    rows=collect(forward)
    for h in handles:
        h.remove()
    assert torch.equal(forward(),actual['y'])
    entries={}
    for name,z,mods in [('qkv',layer.input_layernorm(x[0]),[a.q_proj,a.k_proj,a.v_proj]),
                        ('gate_up',layer.post_attention_layernorm(
                          x+layer.self_attn(layer.input_layernorm(x),position_embeddings=(cos,sin),
                                           attention_mask=actual['kwargs']['attention_mask'])[0])[0],[layer.mlp.gate_proj,layer.mlp.up_proj])]:
        def pack():
            return torch.cat([op.weight for op in mods],0)
        packed=pack()
        def separate():
            return torch.cat([op(z) for op in mods],1)
        def joined():
            return F.linear(z,packed)
        diff=(separate()-joined()).float().abs()
        torch.testing.assert_close(joined(),separate(),atol=.04,rtol=.02)
        samples=events(dict(cat_weight=single(pack),separate_cat=single(separate),
                            packed=single(joined)))
        entries[name]=dict(input=list(z.shape),weight=list(packed.shape),max_abs=diff.max().item(),
                           nonzero=diff.count_nonzero().item(),samples_us=samples)
        print(name,med(samples))
    print(len(rows),[(r['id'],r['tag'],r['op'],r['dims']) for r in rows if r['tag']])
    save('layer',transformers=__version__,reference_revision=REV,ids=IDS,device=rows,joined=entries)

if __name__=='__main__':
    main()
