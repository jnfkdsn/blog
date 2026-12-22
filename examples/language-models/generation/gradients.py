"""Same forward values; compare the parameter derivatives across a KV boundary."""
from copy import deepcopy
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from copying import options, load, batch, VOCAB


def cut(kv, leaves=False):
    return [(k.detach().requires_grad_(leaves), v.detach().requires_grad_(leaves)) for k,v in kv]


def flatten(pairs):
    return tuple(t for pair in pairs for t in pair)


def loss(z,y):
    return F.cross_entropy(z.flatten(0,1),y.flatten())


def backward(original,x,y,mode):
    net = deepcopy(original)
    # Split before the second character, retaining the first two rows of history.
    prefix, suffix = x[:,:2], x[:,2:]
    events = []
    def remember(module, args, values):
        events.append(values)
        values.retain_grad()
    hook = net.embedding.register_forward_hook(remember)
    if mode == "whole":
        z = net(x)[0][:,2:]
    else:
        def compute(ids):
            return net(ids)[1]
        if mode == "checkpoint":
            kv = checkpoint(compute, prefix, use_reentrant=False)
        else:
            kv = compute(prefix)
        if mode == "truncated":
            kv = cut(kv)
        z = net(suffix,kv)[0]
    value = loss(z,y)
    value.backward()
    hook.remove()
    first = events[0].grad
    grads = {n:p.grad.clone() for n,p in net.named_parameters()}
    print(mode, "loss",value.item(),"embedding calls",len(events),
          "activation grad at BOS",None if first is None else first[0,0].norm().item(),
          f"table grad BOS/{VOCAB[x[0, 1]]}", grads["embedding.weight"][x[0, :2]].norm(dim=1).tolist())
    with torch.no_grad():
        for p in net.parameters():
            p.add_(p.grad,alpha=-.1)
        after = net(x)[0][0,2].softmax(-1)
    return z.detach(),grads,after


def bridge(net,x,y,whole,truncated):
    # Split the graph, then explicitly supply the derivatives at its boundary.
    original = net(x[:,:2])[1]
    leaves = cut(original,leaves=True)
    z = net(x[:,2:],leaves)[0]
    loss(z,y).backward()
    for n,p in net.named_parameters():
        torch.testing.assert_close(p.grad,truncated[n])
    at_boundary = [t.grad for t in flatten(leaves)]
    print("boundary gradient norms K1 V1 K2 V2",[v.norm().item() for v in at_boundary])
    key = "layers.0.qkv.weight"
    index = (38,0)  # One coordinate in the first layer V projection
    parts = [torch.autograd.grad(t,net.layers[0].qkv.weight,seed,retain_graph=True)[0][index]
             for t,seed in zip(flatten(original),at_boundary)]
    print("QKV[38,0] via K1 V1 K2 V2", [v.item() for v in parts])
    torch.testing.assert_close(sum(parts),whole[key][index]-truncated[key][index])
    torch.autograd.backward(flatten(original),at_boundary)
    worst = 0.
    for n,p in net.named_parameters():
        torch.testing.assert_close(p.grad,whole[n],rtol=1e-10,atol=1e-11)
        worst=max(worst,(p.grad-whole[n]).abs().max().item())
    print("rebuilt gradient max error",worst)
    net.zero_grad(set_to_none=True)


@torch.no_grad()
def differences(net,x,y,whole,truncated):
    name = "layers.0.qkv.weight"
    w = net.layers[0].qkv.weight
    idx = int((whole[name]-truncated[name]).abs().argmax())
    row,col = divmod(idx,w.size(1))
    original = w[row,col].item()
    frozen = net(x[:,:2])[1]
    h = 1e-5
    def measure(d,recompute):
        w[row,col] = original + d
        kv = net(x[:,:2])[1] if recompute else frozen
        return loss(net(x[:,2:],kv)[0],y).item()
    for refresh,grad in [(True,whole),(False,truncated)]:
        numerical = (measure(h,refresh)-measure(-h,refresh))/(2*h)
        expected = grad[name][row,col].item()
        print(name, row,col,"refresh",refresh,"central",numerical,"autograd",expected)
        assert abs(numerical-expected)<1e-7
    w[row,col] = original


def move_boundary(net,x,y):
    # Row 2 predicting the answer now belongs to the first call.
    a,past = net(x[:,:3])
    b,_ = net(x[:,3:],past)
    first = F.cross_entropy(a[:,2],y[:,0])
    last = F.cross_entropy(b[:,0],y[:,1])
    parameters = tuple(net.parameters())
    full_loss = loss(net(x)[0][:,2:],y)
    grad = torch.autograd.grad(full_loss, parameters)
    moved = torch.autograd.grad((first+last)/2, parameters)
    torch.testing.assert_close(grad,moved,atol=1e-11,rtol=1e-10)
    print("3+1 NLL first vs last",first.item(),last.item(),
          "gradient max error",max((p-q).abs().max().item() for p,q in zip(grad,moved)))


def main():
    args = options(question=True)
    x,y = batch((args.prompt,))
    for tied in [False,True]:
        net=load(args.snapshot)
        if tied:
            net.head.weight = net.embedding.weight
        print("tied",tied)
        if not tied:
            move_boundary(net,x,y)
        ref,g,p = backward(net,x,y,"whole")
        for mode in ("connected","checkpoint","truncated"):
            z,grads,q = backward(net,x,y,mode)
            torch.testing.assert_close(ref,z)
            deltas = {n:(v-grads[n]).abs().max().item() for n,v in g.items()}
            print("max changes logits, grad, parameter, updated p",
                  (z-ref).abs().max().item(),max(deltas.values()),max(deltas,key=deltas.get),
                  (q-p).abs().max().item())
            if mode!="truncated":
                torch.testing.assert_close(grads,g,rtol=1e-10,atol=1e-11)
                torch.testing.assert_close(q,p)
            elif not tied:
                assert grads["embedding.weight"][1].count_nonzero() == 0
        bridge(net,x,y,g,grads)
        differences(net,x,y,g,grads)


if __name__=="__main__":
    main()
