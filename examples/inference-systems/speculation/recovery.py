"""Rollback faults before publication, including a write to a copied tail."""
import torch
from rounds import Session, build, checked, cache_error


def expected_failure(fn, kind, fragment):
    try:
        fn()
    except kind as ex:
        if fragment not in str(ex):
            raise
    else:
        raise AssertionError("expected the injected failure")


def test_source(net, prompt):
    def broken():
        yield 29
        raise RuntimeError("interrupted draft")

    s = Session(net,prompt)
    tables = s.pool.tables.copy()
    expected_failure(lambda:checked(s,broken(),4),RuntimeError,"interrupted draft")
    assert s.pool.tables==tables and s.work is None and not s.pool.pending
    s.check()
    retry = checked(s,iter([29,17]),4)
    clean = Session(net,prompt)
    assert retry==checked(clean,[29,17],4)
    for obj in (s,clean):
        obj.w.cancel(obj.owner)
        assert not obj.pool.tables and len(obj.pool.free())==24
    print("draft iterator","prefix",len(prompt)-1,"no fork, retry",retry[0].tokens,
          "after cancel",len(s.pool.free()))


def test(net, prompt, stage):
    s = Session(net,prompt)
    base, free = s.ready(), s.pool.free()
    before = s.pages.history(base,base.length)
    trial = []
    def record(*_):
        trial.append((s.work,len(s.pool.free())))
    def bad_reference(model,args,out):
        # MiniPages has already written the speculative KV. Corrupt only
        # the independent full forward that follows it.
        if s.work:
            scores,kv = out
            return scores+1,kv

    draft = [29,17]
    snapshot = net.head.weight.clone()
    hook = net.head.register_forward_pre_hook(record)
    ref = net.register_forward_hook(bad_reference) if stage=="compare" else None
    try:
        if stage=="execute":
            net.head.weight.fill_(float("nan"))
        kind, reason = {"execute": (ArithmeticError,"nonfinite scores"),
                        "compare": (AssertionError,"every verifier row"),
                        "verify": (ValueError,"invalid remaining budget")}[stage]
        expected_failure(lambda:checked(s,draft,0 if stage=="verify" else 4), kind, reason)
    finally:
        net.head.weight.copy_(snapshot)
        hook.remove()
        if ref:
            ref.remove()
    old, busy = trial[0]
    assert s.ready() is base and s.tokens==prompt and not s.closed
    assert s.work is None and not s.pool.pending and s.pool.free()==free
    if base.length:
        cache_error(s.pages.history(base,base.length),before)
    s.check()
    retry = s.begin(draft)
    assert retry.number>old.number and old.jobs[0].draft.pages==retry.jobs[0].draft.pages
    # Reused physical pages. An old message must not publish or release them.
    for fn in (lambda:s.finish(old,None,4),lambda:s.abort(old)):
        expected_failure(fn,ValueError,"stale completion")
        assert s.work is retry and s.ready() is base and len(s.pool.free())==busy
    _,scores = s.pages.execute(retry)
    commit = s.finish(retry,scores,4)
    successor = s.check()
    clean = Session(net,prompt)
    want,_,after = checked(clean,draft,4)
    assert (commit,successor,s.tokens)==(want,after,clean.tokens)
    cache_error(s.pages.history(s.ready(),s.ready().length),
                clean.pages.history(clean.ready(),clean.ready().length))
    length = s.ready().length
    for obj in (s,clean):
        obj.w.cancel(obj.owner)
        assert len(obj.pool.free())==24
    print(stage,"prefix",base.length,"free before/during/abort",len(free),busy,len(free),
          "attempts",old.number,retry.number,"commit",commit.tokens,"KV",length,
          "successor",successor,"after cancel",len(s.pool.free()))


if __name__=="__main__":
    with torch.inference_mode():
        net=build()
        for prompt in ([7],[2,5,7],[2,5,7,29]):
            test_source(net,prompt)
            for stage in ("execute","compare","verify"):
                test(net,prompt,stage)
