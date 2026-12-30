"""Static checks need Python alone. --build and --gpu add native calls and assertions."""
from argparse import ArgumentParser
from pathlib import Path

import mt
from reference.scalar import compare, interpret
from targets.partition import Region, Unsupported, candidates, recognize, schedule, transfer_cost


def layer(m,k,n,order):
    @mt.function
    def linear(x,w,b):
        c = x @ w
        y = mt.relu(mt.bias_add(c,b))
        return tuple({"C":c,"Y":y}[i] for i in order)
    return mt.trace(linear,[mt.TensorSpec(s) for s in [(m,k),(k,n),(n,)]])


def inputs(m,k,n):
    return ([[float((i*3+j*5)%9-3) for j in range(k)] for i in range(m)],
            [[float((j*7+t*3)%11-5) for j in range(n)] for t in range(k)],
            [float(j-2) for j in range(n)])


def reject(exception, reason, fn):
    try:
        fn()
    except exception as e:
        if reason not in str(e):
            raise
        return str(e)
    raise AssertionError(f"accepted {reason}")


def pair_costs():
    """Reprice the same plans offline for two inputs with identical W and b."""
    r = recognize(layer(8,3,5,"Y").program.graph)
    sizes = r.sizes()
    plans, _ = candidates(r)
    paired = {}
    for p in plans:
        common = [x for x in p["upload"] if x in ("W","b")]
        saved = sum(transfer_cost(sizes[x]) for x in common)
        single = p["score"]
        total = 2*single - saved
        paired[p["route"]] = total
        print("8 3 5 Y", p["route"], "single", single, "separate", 2*single,
              "saved", saved, "paired", total)
    assert plans[0]["route"] == "cpu"
    assert paired == {"cpu":400, "split":509.25, "cuda":360}


def static():
    for m,k,n,order,best in [(2,3,5,"Y","cpu"), (9,3,5,"Y","cuda"), (9,3,5,"CY","cpu"),
                             (8,257,32,"YC","split"),(1,1,1,"YY","cpu")]:
        r = recognize(layer(m,k,n,order).program.graph)
        assert r == Region(m,k,n,tuple(order))
        ok, refused = candidates(r)
        assert ok[0]["route"] == best
        for p in ok:
            route = p["route"]
            total = dict(cpu=0, split=2*m*n+n, cuda=m*k+k*n+n+m*n*(1+("C" in order)))
            assert p["wire_bytes"]==4*total[route]
        print((m,k,n),order,best,"scores",[(p["route"],p["score"]) for p in ok],refused)
    r = Region(2,257,5,("Y",))
    reject(Unsupported,"K<=256",lambda:schedule(r,"cuda"))
    malformed = layer(2,3,5,"Y").program.graph
    malformed["steps"][0]["shape"]=[3,5]
    try:
        recognize(malformed)
    except ValueError as e:
        assert not isinstance(e,Unsupported)
    else:
        raise AssertionError("accepted inconsistent shapes")
    pair_costs()


def verify_log(region, route, log, count):
    """Predict the complete observed order for this runner, independent of its printer."""
    plan = schedule(region,route)
    expected = [f"route {route} requests={count}"]
    if route=="cpu":
        expected += ["call _mlir_ciface_dot","call _mlir_ciface_post"]*count
    else:
        full = route=="cuda"
        kernels = ["dot_kernel","post_kernel"] if full else ["post_kernel"]
        expected += ["load "+name for name in kernels]
        sizes = region.sizes()
        shared = ["W","b"] if full else ["b"]
        if not full:
            expected += ["call _mlir_ciface_dot"]*count
        expected += [f"H2D {a} {sizes[a]}" for a in shared]
        first = "X" if full else "C"
        for i in range(count):
            expected.append(f"H2D {first}{i} {sizes[first]}")
            expected += [f"launch {f} {i} grid={region.m} block={region.threads}" for f in kernels]
        for i in reversed(range(count)):
            expected += [f"D2H {a}{i} {sizes[a]}" for a in plan["download"]]
            expected += [f"visible {i}" + (" holding=0" if i else "")]
        common = sum(sizes[x] for x in shared)*(count-1)
        peak = count*plan["device_bytes"]-common
        wire = count*plan["wire_bytes"]-common
        expected += [f"released device={peak} wire={wire}"]
    actual = [line for line in log.splitlines() if not line.startswith(
              ("selected ","device ","unavailable "))]
    assert actual==expected, (actual,expected)


def check(bundle, batch, route, **kwargs):
    values, log = bundle.invoke(batch,**kwargs)
    verify_log(recognize(bundle.graph),route,log,len(batch))
    for out,args in zip(values,batch,strict=True):
        compare(bundle.graph,out,interpret(bundle.graph,args))
    return values,log


def pair_calls(build):
    """The selector still prices a cold request. Force each other route to observe it."""
    first = inputs(8,3,5)
    x,w,b = first
    second = ([[v+1 for v in row] for row in x], w, b)
    changed = (second[0], w, [v+1 for v in b])
    for target, route in [("auto","cpu"), ("split","split"), ("cuda","cuda")]:
        bundle = build(8,3,5,"Y",target)
        print("\ncase 8 3 5 Y",target)
        singles = []
        for request in [first,second]:
            values, log = check(bundle,[request],route)
            singles.extend(values)
            print(log,end="")
        pair, log = check(bundle,[first,second],route)
        print(log,end="")
        assert pair == singles and pair[0] != pair[1]
        reject(ValueError,"different snapshots",lambda:bundle.invoke([first,changed]))
        print("same two results, bias change refused")


def integration(root,tool,gpu):
    def build(m,k,n,order,target):
        path = root/f"{m}-{k}-{n}-{order}-{target}"
        return mt.compile(layer(m,k,n,order),output=path,tool=tool,target=target)

    @mt.function
    def one(x):
        return mt.relu(x)

    spec = [mt.TensorSpec((2,))]
    fn = mt.compile(one,inputs=spec,target="auto",tool=tool,output=root/"classic")
    assert fn([-1.,3.])==[0.,3.]
    reject(Unsupported,"need X",lambda:mt.compile(one,inputs=spec,target="cuda",tool=tool,
                                                output=root/"rejected"))
    reject(Unsupported,"K<=256",lambda:build(2,257,5,"Y","cuda"))
    assert not (root/"rejected").exists()
    print("classic CPU fallback and static refusals OK")
    small = inputs(2,3,5)
    classic = mt.compile(layer(2,3,5,"CY"),output=root/"original",tool=tool)
    direct = classic(*small)
    compare(classic.source.program.graph,direct,classic.source.reference(*small))
    print("target=cpu mt_run_v1",direct)
    for m,k,n,order,target,best in [
            (2,3,5,"CY","auto","cpu"), (9,3,5,"Y","auto","cuda"), (9,3,5,"CY","auto","cpu"),
            (8,257,32,"YC","auto","split"), (2,3,5,"Y","split","split"),
            (2,3,5,"CY","split","split"), (2,3,5,"Y","cuda","cuda"),
            (2,3,5,"CY","cuda","cuda"), (1,1,1,"YCC","cuda","cuda")]:
        if not gpu and target!="auto":
            continue
        bundle = build(m,k,n,order,target)
        data = inputs(m,k,n)
        for slot in range(3):
            bad = list(data)
            bad[slot] = None
            for requests in ([bad],[data,bad],[bad,data]):
                reject(ValueError,"missing",lambda:bundle.invoke(requests))
        if gpu:
            assert bundle.decision["selected"]==best
        print("\ncase",m,k,n,order,target)
        if target=="auto":
            _, fallback = check(bundle,[data],"cpu",disable_device=True)
            if not gpu or best!="cpu":
                print(fallback,end="")
            if not gpu:
                continue
        else:
            reject(Unsupported,"visible",lambda:bundle.invoke([data],disable_device=True))
        values, log = check(bundle,[data],best)
        print(log,end="")
        if (m,k,n)==(2,3,5):
            print("returned",values[0])
        if order=="YCC":
            y,a,b = values[0]
            old = b[0][0]
            a[0][0] += 1
            assert b[0][0]==old
        if order=="CY" and m==2:
            e=2.0**-13
            x=[[-1,1+e,0],[0,0,1]]
            w=[[1,0,1,0,1],[1-e,0,1,0,0],[0,2**-149,0,0,0]]
            special = (x,w,[0,-0.,float("nan"),-1,2])
            ((c,y),),_ = check(bundle,[special],best)
            assert c[0][0]==0 and y[1][1]==2**-149 and y[0][2]!=y[0][2]
            print("separate rounding, subnormal and NaN OK")
            second=([[v+1 for v in row] for row in data[0]],*data[1:])
            replies,log=check(bundle,[data,second],best)
            assert replies[0]!=replies[1]
            print(log,end="")
            reject(ValueError,"different snapshots",lambda:bundle.invoke([data,special]))
        if best=="cuda" and m==9:
            msg = reject(RuntimeError,"injected stop",lambda:bundle.invoke([data],stop=True))
            assert "drained\nreleased" in msg and "route cpu" not in msg
            print("after submit",msg.split("block=")[-1].split("\n",1)[1])
    if gpu:
        pair_calls(build)
    print("all requested paths matched their call trace and ordered_f32")


def exported(root,tool):
    import torch
    from demo_frontends import DATA, named_block, ordinary
    print("torch",torch.__version__)
    x = torch.tensor(DATA[0],dtype=torch.float32)
    for name,mod in [("reverse",named_block(torch,"reverse")),("linear",ordinary(torch))]:
        ep = torch.export.export(mod,(x,),strict=True)
        src = mt.from_export(ep,numerics="ordered_f32")
        cpu = mt.compile(src,target="cpu",tool=tool,output=root/(name+"-cpu"))
        fn = mt.compile(src,target="cuda",tool=tool,output=root/name)
        for i in (1,2):
            values,log = fn.invoke([(x*i,)])
            verify_log(recognize(fn.graph),"cuda",log,1)
            torch.testing.assert_close(values[0],src.reference(x*i),atol=0,rtol=0)
            torch.testing.assert_close(values[0],cpu(x*i),atol=0,rtol=0)
            torch.testing.assert_close(values[0],ep.module()(x*i),atol=0,rtol=0)
            print(name,i,fn.graph["returns"],"mt_run_v1 == dot_kernel + post_kernel",values[0])
            for key,v in ep.state_dict.items():
                if "bias" in key:
                    v.add_(3)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--build",type=Path,help="new output directory")
    p.add_argument("--tool",type=Path,default=Path("runs/build/mt-opt"))
    p.add_argument("--gpu",action="store_true",help="require actual CUDA execution")
    p.add_argument("--export",action="store_true",help="PyTorch CPU versus GPU cases only")
    args=p.parse_args()
    if (args.gpu or args.export) and not args.build:
        p.error("provide a new --build directory")
    if args.build:
        args.build.mkdir(parents=True)
        if args.export:
            exported(args.build,args.tool)
        else:
            integration(args.build,args.tool,args.gpu)
    else:
        static()
