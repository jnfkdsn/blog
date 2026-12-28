"""One FlashInfer 0.5.2 FA2 graph. Inspect the actual plan, change one relation at a time."""
from importlib.metadata import version
from math import log
import torch
import flashinfer
from collect_graphs import save, launches

width, hq, hk, d = 16, 16, 8, 128
long = (1025, 3073)
short = (129, 257)
dtype = torch.bfloat16


def ia(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def reference(q, logical, rows, lengths):
    # Logical contiguous history. No page table and no FlashInfer-generated mask.
    results, stats = [], []
    for part, mem, n in zip(q.split(rows), logical, lengths, strict=True):
        k, v = mem[:n].float().repeat_interleave(hq // hk, dim=2).unbind(1)
        score = torch.einsum('rhd,shd->rhs', part.float(), k) * (d ** -0.5)
        end = torch.arange(len(part), device=q.device) + n - len(part)
        score.masked_fill_(torch.arange(n, device=q.device) > end[:,None,None], -torch.inf)
        results.append(torch.einsum('rhs,shd->rhd', score.softmax(-1), v))
        stats.append(score.logsumexp(-1))
    return torch.cat(results), torch.cat(stats)


def read_plan(op, rows, lens):
    p = list(op._plan_info)
    # Offsets in bytes in the installed scheduler.cuh, PrefillPlanInfo::ToVector.
    assert len(p) == 15 and p[13:] == [1,1]
    buf = op._int_workspace_buffer
    def view(field, n):
        return buf[p[field]:p[field]+4*n].view(torch.int32).tolist()
    mask = buf[p[12]:p[12]+p[0]].view(torch.bool).tolist()
    active = sum(mask)
    assert mask == [True]*active + [False]*(p[0]-active)
    assert view(2, 1) == [4]
    return dict(rows=rows, lengths=lens, vector=p, mask=mask,
                request=view(4,active), qtile=view(5,active), tile=view(6,active),
                chunk=view(9,1)[0], merge=view(7,5), partial=view(8,3))


@torch.no_grad()
def run():
    if version("flashinfer-python").split("+")[0] != "0.5.2":
        raise RuntimeError("Recheck the private workspace layout for this FlashInfer version first.")
    torch.manual_seed(211)
    torch.backends.cuda.matmul.allow_tf32 = False
    def normal(*size):
        return torch.randn(size, device="cuda", dtype=dtype)
    logical = [normal(n,2,hk,d) for n in long]
    q = normal(4,hq,d)
    counts = [(n+width-1)//width for n in long]
    ids = torch.randperm(sum(counts)).tolist()
    data = torch.full((len(ids),2,width,hk,d), float('nan'),device='cuda',dtype=dtype)
    for kv, pages in zip(logical, [ids[:counts[0]],ids[counts[0]:]],strict=True):
        pos = torch.arange(len(kv),device=q.device)
        data[ia(pages).long()[pos//width],:,pos%width] = kv

    qo, ind, table, last = (torch.empty(n,dtype=torch.int32,device=q.device)
                             for n in (3,3,len(ids),2))
    work = torch.empty(64*1024**2, dtype=torch.uint8, device=q.device)
    op = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        work,"NHD",use_cuda_graph=True,qo_indptr_buf=qo,
        paged_kv_indptr_buf=ind,paged_kv_indices_buf=table,
        paged_kv_last_page_len_buf=last,backend="fa2")
    storage = (qo,ind,table,last,op._int_workspace_buffer,work,data,q)
    addresses = [t.data_ptr() for t in storage]
    def plan(rows, lengths, **kw):
        a,b = [(n+width-1)//width for n in lengths]
        pages = ids[:a]+ids[counts[0]:counts[0]+b]
        op.plan(ia([0,rows[0],sum(rows)]),ia([0,a,a+b]),ia(pages),
                ia([(n-1)%width+1 for n in lengths]), hq,hk,d,width,causal=True,
                pos_encoding_mode="NONE",q_data_type=dtype,kv_data_type=dtype, **kw)
        return read_plan(op,rows,lengths)

    one,three = (1,3),(3,1)
    reports = {}
    plans = {'A':plan(one,long)}
    for _ in range(3):
        op.run_return_lse(q,data)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        y,lse = op.run_return_lse(q,data)
    def check(tag, rows, lengths, *, stale=False, record=False):
        expect, stats = reference(q,logical,rows,lengths)
        y.fill_(torch.nan)
        lse.fill_(torch.nan)
        if record:
            profile = launches(tag,g.replay)
            assert profile["runtime"].count("cudaGraphLaunch") == 1
        else:
            g.replay()
            profile = None
        errs = (y.float()-expect).abs().flatten(1).amax(1)
        lerr = (lse.float()*log(2)-stats).abs().max().item()
        assert torch.isfinite(errs).all()
        if stale:
            assert errs.max().item() > .05
        else:
            fresh, new_lse = op.run_return_lse(q,data)
            assert torch.equal(y,fresh) and torch.equal(lse,new_lse)
            assert errs.max().item() < (.006 if tag == "tiny" else .003) and lerr < .001
        assert addresses == [t.data_ptr() for t in storage]
        reports[tag] = dict(errors=errs.tolist(),lse_error=lerr,trace=profile,
                            peak=expect.abs().max().item(),
                            cast=(expect.bfloat16().float()-expect).abs().max().item())
        print(tag,errs.tolist(),lerr)
        return y.clone()
    baseline = check("A",one,long,record=True)
    old = check("stale",three,long,stale=True)
    assert torch.equal(old,baseline)
    plans['B'] = plan(three,long)
    changed = check("B",three,long,record=True)
    # Move the entire page pool by one page, then adjust *only* physical IDs.
    first = table[:4].tolist()
    data.copy_(data.roll(1,0))
    table.add_(1).remainder_(len(ids))
    ids[:] = [(p+1)%len(ids) for p in ids]
    moved = check("moved",three,long)
    assert torch.equal(changed,moved)
    migration = [first, table[:4].tolist()]
    plans["short"] = plan(three,short)
    check("short",three,short,record=True)
    plans["tiny"] = plan(three,(17,17))
    check("tiny",three,(17,17),record=True)
    # Restore all metadata. The physical data still occupies the shifted pages.
    plans["back"] = plan(one,long)
    assert torch.equal(check("back",one,long),baseline)
    torch.cuda.synchronize()
    # With >= 72 SMs the 18 tasks at 16 pages may fit. Choose an
    # actually excessive count, without exceeding allocated page storage.
    capacity = plans["A"]["vector"][0]
    refusal = next((c for c in range(16,0,-1)
                    if sum((p+c-1)//c for p in counts)>capacity),None)
    if refusal is None:
        raise RuntimeError("This input cannot exceed the measured capacity even at one page.")
    rejected = False
    try:
        plan(three,long,fixed_split_size=refusal)
    except RuntimeError as exc:
        if "new batch size should not exceed padded batch size" not in str(exc):
            raise
        rejected = True
    assert rejected # no replay on a partially updated wrapper
    save("schedule",dict(flashinfer=version("flashinfer-python"),plans=plans,
                         checks=reports, moved_ids=migration, workspace_bytes=[t.numel()
                         for t in (op._int_workspace_buffer,work)], rejected=rejected, refusal_pages=refusal))


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    run()
