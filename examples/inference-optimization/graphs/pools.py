"""Observe only native PyTorch allocator segments from these captures."""
import gc
import torch
from collect_graphs import save


def snapshot(tokens):
    torch.cuda.synchronize()
    segments = []
    for t in tokens:
        for s in torch.cuda.memory_snapshot(t):
            blocks = [[b['state'], b['size'], b['requested_size']] for b in s['blocks']]
            assert sum(b[1] for b in blocks)==s['total_size']
            segments.append(blocks)
    return segments


def trial(shared,x):
    # Use the same capture stream and replay order, never overlap the two.
    stream = torch.cuda.current_stream()
    def capture(add,pool=None):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream,pool=pool):
            tmp = x+add
            out = tmp*2
            address = tmp.data_ptr()
            del tmp
        return g, out, address
    a,y,pa = capture(1)
    tokens = [a.pool()]
    first = snapshot(tokens)
    b,z,pb = capture(3,a.pool() if shared else None)
    if b.pool() not in tokens:
        tokens.append(b.pool())
    second = snapshot(tokens)
    assert len(tokens)==(1 if shared else 2)
    x.fill_(4)
    a.replay()
    b.replay()
    assert torch.all(y==10) and torch.all(z==14)
    view,copy = y[:3],y[:3].clone()
    x.fill_(9)
    a.replay()
    b.replay()
    assert torch.all(y==20) and torch.all(z==24)
    readings = dict(view=view.tolist(),copy=copy.tolist(),other=z[:3].tolist())
    assert torch.all(copy==10) and torch.all(view==20)
    del a,b
    gc.collect()
    outputs = snapshot(tokens)
    del y,z
    gc.collect()
    last_view = snapshot(tokens)
    del view
    gc.collect()
    # Tokens are identifiers. They do not own the tensors.
    released = snapshot(tokens)
    torch.cuda.empty_cache()
    trimmed = snapshot(tokens)
    return dict(same_temp=pa==pb,readings=readings,first=first,second=second,
                outputs=outputs,last_view=last_view,released=released,trimmed=trimmed)


if __name__ == '__main__':
    assert torch.cuda.get_allocator_backend()=='native'
    torch.cuda.set_stream(torch.cuda.Stream())
    x = torch.ones(1024*1024,device='cuda',dtype=torch.float32)
    for i in range(3):
        (x+i)*2
    results = {k:trial(k=="shared",x) for k in ("private","shared")}
    print(results)
    save("pools",results)
