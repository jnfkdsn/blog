"""Verify the isolated planner and capture only a frozen, already prepared invocation."""
from forecast import CASES,predict,choose
from fixture import (Base,Plan,Scene,bits,launches,median,metrics,options,preflight,
                     sample_checked,save,torch,wall)
from edit_fa2 import trial


def guards(cls):
    s = Scene(CASES["middle"])
    ids = list(range(6))
    args = s.args(ids)
    buf = torch.empty(32<<20,dtype=torch.uint8,device="cuda")
    op = cls(buf,"NHD",backend="fa2",use_cuda_graph=True,qo_indptr_buf=torch.empty_like(args[0]),
             paged_kv_indptr_buf=torch.empty_like(args[1]),paged_kv_indices_buf=torch.empty_like(args[2]),
             paged_kv_last_page_len_buf=torch.empty_like(args[3]))
    def plan(**kw):
        op.plan(*args,16,8,128,16,causal=True,q_data_type=s.q.dtype,kv_data_type=s.q.dtype,**kw)
    plan()
    capacity = int(op._plan_info[0])
    y,z = op.run_return_lse(s.q,s.kv)
    err = metrics(y[0],z[0],s.oracle(0))
    assert err["y"]<.005 and err["ln"]<.01
    try:
        plan(fixed_split_size=choose(s.pages))
    except RuntimeError as e:
        assert "new batch size should not exceed padded batch size" in str(e)
    else:
        raise AssertionError("expected capacity guard in 0.5.2")
    force = Plan(s,ids,options(32),cls)
    off = Plan(s,ids,options("whole"),cls)
    assert force.desc["width"]==32 and not off.desc["split"]
    return dict(capacity=capacity,graph_error=err,forced_rejected=True,
                supplied=force.desc["width"],disabled=off.desc["width"])


def check(name,t,cls):
    scene = Scene(t["lengths"])
    ids = range(len(scene.pages))
    ps = dict(native=Plan(scene,ids,{}),trial=Plan(scene,ids,{},cls))
    refs = [scene.oracle(i) for i in ids]
    result = {}
    for k,p in ps.items():
        assert p.desc["width"]==t[k] and p.desc["tasks"]==t["tasks"][int(k=="trial")]
        y,z = p.call()
        if k=="native":
            base = y,z
        errors = [metrics(y[i],z[i],ref) for i,ref in enumerate(refs)]
        assert all(e["y"]<.005 and e["ln"]<.01 for e in errors)
        delta = [bits(a,b) for a,b in zip(base,(y,z))]
        if t["hot"]=="same":
            assert not any(delta)
        result[k] = dict(plan=p.desc,errors=errors,changed=delta,trace=launches(p.fast),
                         plan_us=wall(p.prepare,17),call_us=wall(lambda:(p.prepare(),p.fast()),17))
    times, checks = sample_checked(ps,refs,rounds=25)
    print(name,{k:median(v) for k,v in times.items()},flush=True)
    return dict(result=result,us=times,checks=checks)


if __name__=="__main__":
    with torch.inference_mode():
        preflight(1600)
        cls,src = trial()
        pred = predict()
        save("holdout",source=src,guards=guards(cls),prediction=pred,
             rows={k:check(k,t,cls) for k,t in pred.items()})
