"""Chapters 28–31. Controlled stream orders and batch composition on Qwen3."""
import json
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.qwen3 import Group, Forward
from engine.inflight import Window
from measure import load, AutoTokenizer


def compare(left, right):
    a, b = left.double().cpu(), right.double().cpu()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("nonfinite")
    p, q = a.softmax(-1), b.softmax(-1)
    return dict(top=[int(x.argmax()) for x in (p,q)], tv=float((p-q).abs().sum()/2),
                changed=int((a!=b).sum()), max=float((a-b).abs().max()))


def reuse(net, old, new):
    """One shared frame, copied KV; O and N are the actual device writes.
    R is an intentionally unsafe early host handoff in the first two paths.
    """
    length = len(old)
    def source(ids):
        g = Group.allocate(net, torch.tensor([ids+[0]], device='cuda'))
        Forward([(g,0,length)], 'none')(net)
        return g.store
    history = dict(O=source(old), N=source(new))
    group = Group.allocate(net, torch.tensor([new+[0]], device='cuda'))
    def probe():
        return Forward([(group,length,length+1)])(net)[0]
    group.store.copy_(history['N'])
    reference = probe()
    streams = {'O':torch.cuda.Stream(), 'N':torch.cuda.Stream()}
    streams['D'] = streams['N']
    runs = []
    for path in ('NOD','NDO','OND'):
        w = Window(1,length+1)
        before = w.open('A')
        op = w.issue([(before,old)])
        w.cancel(before)
        after = w.open('A')
        group.store.fill_(float('nan'))
        previous = torch.cuda.Event()
        previous.record()
        def handoff():
            # Direct use of finish without an acknowledged last write is the fault.
            if path == 'OND':
                assert not w.retire(op, {length-1:0})  # dummy host notification
            else:
                w.pool.finish(before,op.jobs[0].draft,abort=True)
                w.pool.drop(before)
            return w.issue([(after,new)])
        if path != 'OND':
            fresh = handoff()
        for step in path:
            stream = streams[step]
            with torch.cuda.stream(stream):
                stream.wait_event(previous)
                if step == 'D':
                    seen = probe()
                else:
                    group.store[..., :length, :].copy_(history[step][..., :length, :])
                previous = torch.cuda.Event()
                previous.record()
            if path == 'OND' and step == 'O':
                previous.synchronize()
                fresh = handoff()
        previous.synchronize()
        assert fresh.jobs[0].draft.pages == op.jobs[0].draft.pages == (0,)
        final = probe()
        same = torch.equal(group.store[..., :length, :],history['N'][..., :length, :])
        assert same == (path == 'OND')
        runs.append(dict(path=path, frame=0, old=before, new=after, new_kv=same,
                         at_read=compare(reference,seen), drained=compare(reference,final)))
    return runs


def exchange(net, tokens):
    """Prepare the next call before the samples exist, reverse two rows on device."""
    ids = torch.tensor([row+[0] for row in tokens],device='cuda')
    a, b = (Group.allocate(net, t[None,:]) for t in ids)
    n = len(tokens[0])
    first = Forward([(a,0,n),(b,0,n)])
    second = Forward([(b,n,n+1),(a,n,n+1)])
    index = torch.tensor([1,0],device='cuda')
    sampled = first(net).argmax(-1)
    # Forward copied the flattened inputs at construction. Patch that buffer.
    second.ids.copy_(sampled.index_select(0,index))
    logits = second(net)
    return dict(answer=sampled.tolist(), input=second.ids.tolist(),
                successor=logits.argmax(-1).tolist())


def save_scores(path, inputs, x, eight):
    # Dictionary encoding is lossless: no rounding beyond the original BF16.
    rows = [z.cpu().tolist() for z in (x, eight)]
    values = sorted(set(rows[0]).union(rows[1]))
    index = {v:i for i,v in enumerate(values)}
    data = {"inputs":inputs, "values":values}
    for key,row in zip(("solo","eight"),rows):
        ids = [index[v] for v in row]
        data[key] = [ids[j:j+128] for j in range(0,len(ids),128)]
    with Path(path).open("w") as out:
        json.dump(data,out,allow_nan=False,separators=(',',':'))
        out.write("\n")


def study(net, tokens, scores_file=None):
    # The same prefix is scored by the same full-forward function throughout.
    # Only request count, order, or neighbor varies. Project just the last row.
    def scores(rows):
        g = Group.allocate(net,torch.tensor(rows,device='cuda'))
        return Forward([(g,0,len(rows[0]))])(net)
    a,b = tokens
    x = scores([a])[0]
    runs = {}
    for label,rows,i in [('repeat',[a],0),('pair',[a,b],0),('swap',[b,a],1),
                         ('other',[a,a],0),('eight',[a]+[b]*7,0)]:
        y = scores(rows)[i]
        runs[label] = compare(x,y)
        if label=='pair':
            pair = y.clone()
        elif label == 'eight':
            eight = y.clone()
        elif label in ('swap','other'):
            runs[label+'_vs_pair'] = compare(pair,y)
    if scores_file is not None:
        save_scores(scores_file, tokens, x, eight)
    # Keep the exact tensor used for runs["eight"].
    p,q = [z.double().cpu().softmax(-1).cumsum(0) for z in (x,eight)]
    i = int((p-q).abs().argmax())
    u = float((p[i]+q[i])/2)
    def draw(cdf):
        return int(torch.searchsorted(cdf,torch.tensor(u,dtype=torch.double),right=True))
    if not (0 <= u < 1 and p[i] != q[i]):
        return dict(runs=runs, split=None)
    aa,bb = a+[draw(p)], a+[draw(q)]
    assert aa[-1] != bb[-1]
    fixed = scores([aa]+[b+[0]]*7)[0]
    free = scores([bb]+[b+[0]]*7)[0]
    solo = scores([aa])[0]
    # Teacher forcing in the framework on a complete sequence, aligned to t-1.
    ref = net(torch.tensor([aa], device='cuda'),use_cache=False).logits[0,-2]
    return dict(runs=runs, split=dict(i=i, cdf=[float(p[i]),float(q[i])],u=u,
                 choices=[aa[-1],bb[-1]],
                 intervals=[[t,float(cdf[t-1]) if t else 0.,float(cdf[t])]
                            for cdf,t in [(p,aa[-1]),(q,bb[-1])]],
                 fixed=compare(solo,fixed), free=compare(solo,free),
                 same_batch_changed_token=compare(fixed,free),
                 teacher=compare(x,ref),
                 logp=[float(z.double().log_softmax(-1)[aa[-1]]) for z in (x,eight,ref)]))


@torch.inference_mode()
def main(path, scores_file=None):
    net,_,meta = load(path)
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    texts = ["河水从山间流向平原。太阳落山之后，", "图书馆今天借出了七本关于天文的书。"]
    ids = [tok.encode(t,add_special_tokens=False) for t in texts]
    n = min(map(len,ids))
    inputs = [row[:n] for row in ids]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = dict(meta={k:meta[k] for k in ('device','revision','cuda','torch','transformers')},
                      texts=texts,inputs=inputs,exchange=exchange(net,inputs),
                      reuse=reuse(net,*inputs),batch=study(net,inputs,scores_file))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("--scores",type=Path,help="save both full score vectors for the CPU study")
    args = parser.parse_args()
    main(args.model,args.scores)
