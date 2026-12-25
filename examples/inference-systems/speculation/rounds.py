"""Multi-round speculative generation with separate scratch KV and committed pages."""
from pathlib import Path
import sys
from random import Random
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.inflight import Batch, Job, MiniPages, Window
from engine.mini import build
from engine.speculative import verify, sample
from checks.numeric import cache_error, error


class Session:
    """One outstanding attempt. The final input token has not been consumed yet."""
    def __init__(self, net, prompt):
        self.w = Window(24,2)
        self.pool = self.w.pool
        self.pages = MiniPages(net,self.pool)
        self.owner = self.w.open("A")
        self.tokens = list(prompt)
        self.closed = False
        self.serial = 0
        self.work = None
        if len(prompt)>1:
            b = self.w.issue([(self.owner,prompt[:-1])])
            self.w.retire(b,self.pages.execute(b)[0])

    def begin(self, draft):
        if self.closed or self.work or not self.w.active(self.owner):
            raise ValueError("request unavailable")
        # A proposer may return a single-use iterator or fail between tokens.
        # Acquire no page references until we have an immutable input.
        ids = (self.tokens[-1],*draft)
        at = self.ready().length
        assert at == len(self.tokens)-1
        self.serial += 1
        work = ("attempt",self.serial)
        self.pool.fork(self.owner,work)
        try:
            t = self.pool.reserve(work,len(ids),self.pages.copy)
        except Exception:
            self.pool.drop(work)
            raise
        self.work = Batch(self.serial,(Job(work,at,ids,t),))
        return self.work

    def _job(self, batch):
        if self.work is None or self.work is not batch:
            raise ValueError("stale completion")
        j, = batch.jobs
        return j

    def abort(self, batch):
        """Failure completion. Caller must first confirm the final device access."""
        j = self._job(batch)
        self.pool.finish(j.owner, j.draft, abort=True)
        self.pool.drop(j.owner)
        self.work = None

    def finish(self, batch, scores, remaining, eos=None, proposal=None, rng=None):
        # Only after the backend confirms all accesses to batch have finished.
        j = self._job(batch)
        if not self.w.active(self.owner):
            self.abort(batch)
            return None
        try:
            if not torch.isfinite(scores).all():
                raise ArithmeticError("nonfinite scores")
            if proposal is None:
                rows = scores.argmax(-1).tolist()
            else:
                rows = [dict(enumerate(row)) for row in scores.softmax(-1).tolist()]
            picked = verify(j.ids[1:],rows,remaining,eos,proposal=proposal,rng=rng)
        except BaseException:
            self.abort(batch)
            raise

        self.pool.finish(j.owner,j.draft)
        self.work = None
        try:
            # Publish only the verified length. A partial last page stays allocated.
            self.pool.drop(self.owner)
            self.pool.fork(j.owner,self.owner,j.start+picked.keep)
            self.tokens.extend(picked.tokens)
            self.closed = picked.pending is None
            return picked
        finally:
            self.pool.drop(j.owner)

    def ready(self):
        return self.pool.current(self.owner)

    def check(self):
        t = self.ready()
        assert len(self.tokens)-t.length in (0,1)
        if not self.closed:
            assert t.length == len(self.tokens)-1
        net = self.pages.model
        if t.length:
            history = self.pages.history(t,t.length)
            _, ref = net(torch.tensor([self.tokens[:t.length]]))
            cache_error(history,ref)
        else:
            # A one-token prompt is entirely pending.
            assert not t.pages
            history = None
        if not self.closed:
            out, _ = net(torch.tensor([[self.tokens[-1]]]),history)
            full, _ = net(torch.tensor([self.tokens]))
            error(out[0,-1],full[0,-1],"independent successor")
            return int(out[0,-1].argmax())


def checked(session,draft,limit,eos=None,q=None,rng=None):
    base = session.tokens.copy()
    b = session.begin(draft)
    try:
        _, scores = session.pages.execute(b)
        gold,_ = session.pages.model(torch.tensor([base+list(b.jobs[0].ids[1:])]))
        error(scores,gold[0,len(base)-1:],"every verifier row")
    except BaseException:
        # MiniPages runs synchronously on CPU. An enqueue error or timeout on
        # an asynchronous backend alone would NOT authorize this release.
        session.abort(b)
        raise
    result = session.finish(b,scores,limit,eos,q,rng)
    nxt = session.check()
    return result,scores.argmax(-1).tolist(),nxt


@torch.inference_mode()
def main():
    net=build()
    for d,n,eos in [([13,17],3,None),([29,13],3,None),([29,17],3,None),([29,17],4,None),
                    ([29,17],1,None),([29,17],3,17),([29,13],3,17),
                    ([29,17,2],5,None),([29,13,2],4,None),([29,17,2],4,29)]:
        s=Session(net,[2,5,7])
        t,rows,nxt=checked(s,d,n,eos)
        print(d,"limit",n,"eos",eos,"rows",rows,"commit",t.tokens,t.reason,
              "accepted",t.accepted,"KV",s.ready().length,"pages",len(s.ready().pages),
              "pending",t.pending,"successor",nxt)
        if eos is None:
            for j,x in enumerate(t.tokens):
                y,_=net(torch.tensor([s.tokens[:3+j]]))
                assert x==int(y[0,-1].argmax())
        s.w.cancel(s.owner)
        assert len(s.pool.free())==24

    # Two independent generators. Draft uses a uniform mixture with the actual target.
    token_rng,decision_rng=Random(319),Random(6)
    s=Session(net,[2,5,7])
    while not s.closed:
        d,q=[],[]
        for _ in range(3):
            z,_=net(torch.tensor([s.tokens+d]))
            p=z[0,-1].softmax(-1)
            q.append(dict(enumerate((.4*p+.6/len(p)).tolist())))
            d.append(sample(q[-1],token_rng))
        t,_,nxt=checked(s,d,15-len(s.tokens),None,q,decision_rng)
        print("sample",d,t.tokens,t.reason,"published",s.ready().length,"next argmax",nxt)
    s.w.cancel(s.owner)
    assert len(s.pool.free())==24
    s=Session(net,[2,5,7])
    b=s.begin([29,17])
    s.w.cancel(s.owner)
    other=s.w.open("A")
    assert len(s.pool.free())<24
    _,rows=s.pages.execute(b)
    assert s.finish(b,rows,3) is None and s.pool.current(other).length==0
    assert len(s.pool.free())==24
    try:
        s.finish(b,rows,3)
    except ValueError:
        print("late completion discarded, duplicate rejected, all pages returned")
    else:
        raise AssertionError("duplicate publication")


if __name__=="__main__":
    main()
