"""First inspect a singleton and its peers, then fit a policy on separate calibration shapes."""
from fixture import Plan, Scene, bits, graph, median, metrics, options, preflight, sample, save, torch


def invariance():
    s = Scene([3073,1025,256,4609])
    truth = s.oracle(0)
    tests = [[0],[0,1],[1,0],[0,2],[0,3],[0,1,2,3]]
    rows = []
    for w in ("auto",16,64,"whole"):
        for ids in tests:
            p = Plan(s,ids,options(w))
            i = ids.index(0)
            y,z = (x[i].clone() for x in p.call())
            repeated = [sum(bits(a,x[i]) for a,x in zip((y,z),p.call())) for _ in range(12)]
            errors = metrics(y,z,truth)
            assert errors["y"] < .005 and errors["ln"] < .01
            if len(ids)==1:
                first = y,z
            rows.append(dict(mode=w,ids=ids,repeat_max=max(repeated),tasks=p.desc["tasks"],
                             segments=p.desc["request"].count(i), width=p.desc["width"],
                             errors=errors,dy=bits(first[0],y),dz=bits(first[1],z)))
    return rows


def calibration():
    rows = []
    for lengths in [[257],[1025],[3073],[6145],[8193],[1025,3073],[4097,4097],[4097]*4]:
        scene = Scene(lengths)
        ps = {str(w):Plan(scene,range(len(lengths)),options(w))
              for w in ["auto","whole",8,16,32,64,128]}
        graphs = {k:graph(p.fast) for k,p in ps.items()}
        t = sample(graphs,rounds=15)
        desc = {k:[p.desc["width"], p.desc["tasks"]] for k,p in ps.items()}
        rows.append(dict(lengths=lengths, plans=desc, us=t))
        print(lengths, {k:median(v) for k,v in t.items()},flush=True)
        del graphs, ps
    return rows


if __name__=="__main__":
    with torch.inference_mode():
        preflight(1800)
        save("sweep", batch=invariance(), fit=calibration())
