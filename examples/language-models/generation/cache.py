"""KV cache on fixed inputs: all partitions, offset masks and selective invalidation."""
from copy import deepcopy
import torch
from torch.nn import functional as F
from copying import options, load, batch, ALL


def compare(a, b):
    torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
    return (a-b).abs().max().item()


def kv_errors(xs, ys):
    return [max((u-v).abs().max().item() for u,v in zip(x,y)) for x,y in zip(xs,ys)]


def append(net, ids, past, mode="offset", *, open_layers=()):
    # Re-express attention with SDPA to compare masks with the explicit reference.
    p = past[0][0].size(-2)
    b,s = ids.shape
    pos = torch.arange(s) + (0 if mode=="reset" else p)
    x = net.embedding(ids) + net.position(pos)
    mask = torch.arange(p+s)[None, :] <= (p+torch.arange(s))[:, None]
    opts = {"attn_mask": mask}
    if mode == "corner":
        opts = {"is_causal": True}
    elif mode == "open":
        opts = {}
    kv = []
    def norm(x, w):
        return x*torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)*w
    for index,(layer,(pk,pv)) in enumerate(zip(net.layers,past,strict=True)):
        projections = layer.qkv(norm(x,layer.norm1)).chunk(3,dim=-1)
        q,k,v = [t.reshape(b,s,layer.heads,-1).transpose(1,2) for t in projections]
        k,v = torch.cat((pk,k),2), torch.cat((pv,v),2)
        kv.append((k,v))
        # For the layer-by-layer intervention, keep all other masks unchanged.
        layer_opts = {} if index in open_layers else opts
        read = F.scaled_dot_product_attention(q,k,v,dropout_p=0.,**layer_opts)
        x = x + layer.proj(read.transpose(1,2).reshape(b,s,-1))
        z = norm(x,layer.norm2)
        x = x + layer.down(F.silu(layer.gate(z))*layer.up(z))
    return net.head(norm(x,net.norm)),kv


@torch.no_grad()
def main():
    net = load(options().snapshot)
    ids, _ = batch(ALL)
    ref, full = net(ids)
    worst = 0.
    for bits in range(8):
        ends = [i+1 for i in range(3) if bits & (1<<i)] + [4]
        p, past = 0, None
        for end in ends:
            logits,past = net(ids[:,p:end],past)
            worst = max(worst,compare(logits,ref[:,p:end]))
            for layer,full_layer in zip(past,full,strict=True):
                for a,b in zip(layer,full_layer):
                    worst = max(worst,compare(a,b[:,:,:end]))
            p = end
    print(torch.__version__,"4 prompts, 8 partitions, all logits/keys/values max abs",worst)
    for p in [2,3]:
        past = net(ids[:,:p])[1]
        for mode in ("offset","corner","open","reset"):
            z,kv = append(net,ids[:,p:],past,mode)
            errs = (z-ref[:,p:]).abs().amax((0,2)).tolist()
            print("past",p,mode,"max per row",errs,"max KV by layer",kv_errors(kv,full))
            if mode=="offset" or (p==3 and mode=="open"):
                compare(z,ref[:,p:])

    # Keep the same past and flip only the last input in a two-token suffix.
    past = net(ids[:,:2])[1]
    other = ids[:,2:].clone()
    other[:,-1] = 7 - other[:,-1]
    for mode in ("offset","corner","open"):
        z,_ = append(net, ids[:,2:], past, mode)
        z2,_ = append(net, other, past, mode)
        if mode != "open":
            compare(z[:,0],z2[:,0])
        print(mode,"change to first new row after editing future", (z[:,0]-z2[:,0]).abs().max().item())
    for change in ("head", "first_proj"):
        changed = deepcopy(net)
        w = changed.head if change=="head" else changed.layers[0].proj
        w.weight.neg_()
        now,truth = changed(ids)
        mixed,stored = changed(ids[:,2:],past)
        err = (now[:,2:]-mixed).abs().max().item()
        print(change,"prefix KV differences",kv_errors(past,changed(ids[:,:2])[1]),
              "stale vs fresh logits",err,"new vs original", (now-ref).abs().max().item())
        if change == "head":
            compare(now[:,2:],mixed)
            torch.testing.assert_close(stored,truth)
    # Compare an evicted prefix with a fresh start at the same absolute coordinates.
    full_past = net(ids[:,:3])[1]
    short = [(k[:,:,1:],v[:,:,1:]) for k,v in full_past]
    shifted = deepcopy(net)
    shifted.position.weight[:3].copy_(net.position.weight[1:4])
    local = shifted(ids[:,1:3])[1]
    print("drop BOS vs replay at same coordinates, KV by layer",kv_errors(short,local))
    err = (shifted(ids[:,3:],short)[0]-shifted(ids[:,3:],local)[0]).abs()
    for i,text in enumerate(ALL):
        delta = max((a[i]-b[i]).abs().max().item() for a,b in zip(short[1],local[1]))
        print(text, "layer 2 KV", delta, "last logits",err[i].max().item())


if __name__=="__main__":
    main()
