"""All times are hypothetical. Do not infer device speed from this experiment."""
from itertools import product
from math import ceil

from read import HERE, counts, load


def pipeline(extra=0, copy=0, slots=2):
    # One communication stream, one compute stream. D0,D1,C0,C1 for two slots.
    net = gpu = free = 0
    events = []
    for i in range(2):
        d = max(net, free) + copy
        net = d+3
        f = max(net,gpu)
        gpu = f+5+(extra if (slots==2 and i==0) else 0)
        events.append([d,net,f,gpu])
        if slots==1:
            free = net = gpu+2
            events[-1].extend([gpu,net])
    if slots==2:
        for ev in events:
            start = max(net,ev[3])
            net = start+2
            ev.extend([start,net])
    return events


def overlap_load(together):
    # Two hot spots, each rank has one large and three small steps.
    a = [7,1,1,1]
    b = a if together else a[1:]+a[:1]
    rounds = [max(x,y) for x,y in zip(a,b)]
    return rounds,sum(rounds),2*sum(rounds)-sum(a)-sum(b)


def handoff(x, ack, experts_first):
    forward = 52+x if experts_first else 52
    arrival = x if experts_first else 52+x
    ready = max(forward,56)+ack
    return arrival,ready,ready+8,arrival <= 60 and ready+8 <= 72


def uniform_time(m, a, factor, link, skew=1, layers=12):
    # Same four GPUs, equal micro-batches. a=0 is interleaved EP.
    b = 96/m
    f = 4-a if a else 4
    attend = 4*b/(a or 4)
    expert = (4*b*skew+64)/f * (factor if a else 1)
    d = c = 2 + b*(link if a else 0.25)
    if not a and m == 1:
        return layers*(attend+expert+d+c)
    if a:
        loop = attend+d+expert+c
        period = max(attend,expert,d,c,loop/m)
        shift = attend+d
    else:
        # F_i starts just after A_{i+1}. D_i must fit in the intervening period.
        period = max(attend+expert,d,c,(attend+expert+c)/(m-1))
        shift = attend+period
        loop = shift+expert+c
        tight = max(attend+d+expert, c, (attend+d+expert+c)/m)
        if (m*layers-1)*tight+attend+d+expert+c < (m*layers-1)*period+loop:
            period, shift = tight, attend+d
            loop = shift+expert+c
    busy = {"A":[],"F":[],"D":[],"C":[]}
    for i in range(m*layers):
        t = i*period
        for k,start,end in [("A",0,attend),("D",attend,attend+d),
                          ("F",shift,shift+expert),("C",shift+expert,loop)]:
            busy[k].append((start+t,end+t))
        assert shift+1.e-8 >= attend+d and loop <= m*period+1.e-8
    if not a:
        busy["A"] += busy.pop("F")
    for resource in busy.values():
        intervals = sorted(resource)
        assert all(x[1]<=y[0]+1.e-8 for x,y in zip(intervals, intervals[1:]))
    return (m*layers-1)*period+loop


def layer_time(m, a, factor, link, skew=1, layers=12):
    """Keep the same micro-batches. Let the gap between launches vary over a layer."""
    b = 96/m
    A = 4*b/(a or 4)
    F = (4*b*skew+64)/(4-a) * (factor if a else 1)
    D = C = 2 + b*(link if a else .25)
    tau = A+D+F+C
    if a:
        # Four separate resources. The final gap absorbs any wait for feedback.
        gap = max(A,D,F,C)
        period = max(tau,m*gap)
        lower = max((m*layers-1)*gap+tau, (m-1)*gap+layers*tau)
    elif m==1:
        return layers*tau
    else:
        # One compute stream per group, A0...A(m-1) then F0...F(m-1).
        # Fall back to the uniform candidates if this template cannot fit.
        if D>A or C>F:  # D == C; both fit between consecutive compute blocks
            return float("inf")
        period = m*(A+F)
        lower = period*layers+C
    chains = [0]*m
    calendars = {r:[] for r in "ADFC"}
    for layer in range(layers):
        start = layer*period
        for i in range(m):
            att = start+i*(gap if a else A)
            send = att+A
            ffn = send+D if a else start+m*A+i*F
            ret = ffn+F
            assert att+1e-8>=chains[i] and ffn+1e-8>=send+D
            chains[i] = ret+C
            for stage,t,dur in zip("ADFC",(att,send,ffn,ret),(A,D,F,C)):
                calendars[stage].append((t,t+dur))
    if not a:
        calendars["A"].extend(calendars.pop("F"))
    for cal in calendars.values():
        cal.sort()
        assert all(x[1]<=y[0]+1e-8 for x,y in zip(cal,cal[1:]))
    assert abs(max(chains)-lower)<1e-7
    return max(chains)


def round_time(m, a, factor, link, skew=1, layers=12):
    args = (m,a,factor,link,skew,layers)
    return min(uniform_time(*args),layer_time(*args))


def sweep():
    for factor, link, skew in [(1,.5,1),(.5,.5,1),(.5,2.,1),(.5,2.25,1),(.5,3.,1),(.5,.5,1.5)]:
        for role in ("EP","AFD"):
            layouts = list(product(([0] if role=="EP" else [1,2,3]), [1,2,3,4]))
            uniform = [(uniform_time(m,a,factor,link,skew),a,m) for a,m in layouts]
            choices = [(round_time(m,a,factor,link,skew),a,m) for a,m in layouts]
            print(role, "uniform best", min(uniform))
            print(role,factor,link,skew,"best",min(choices),"all",choices)


if __name__ == "__main__":
    for kwargs in ({"slots":1},{},{"copy":2},{"extra":6}):
        print("dispatch expert combine",kwargs,pipeline(**kwargs))
    for same in (True,False):
        print("joint slow",same,overlap_load(same))
    for x,ack in ((12,4),(8,4),(8,5)):
        for other in (True,False):
            print("joint x,ack,EP first",x,ack,other,handoff(x,ack,other))
    qwen = load(HERE/"routes.json")
    picks = sum(qwen["picks"], [])
    for group in (4,2):
        # At node granularity both attention ranks start on the first host.
        src = [0]*8+[1]*8 if group==4 else [0]*16
        _, rows = counts(picks, src, lambda e:e//(256//group), group)
        copies = sum(sum(r[group//2:]) for r in rows)
        ticks = ceil(copies * qwen["hidden"] * 4 / 28672)
        print("units",group,"copies",copies,"ticks",ticks, "KV first",handoff(ticks,4,False))
    sweep()
