"""A record with missing observations. --reveal prints the additional probes."""
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.mini import build, packed
from engine.rows import plan_rows
from checks.numeric import error


def difference(x, y):
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        return "nonfinite"
    return round(float((x-y).abs().max()), 9)


@torch.inference_mode()
def reports():
    net = build()
    case = json.loads((ROOT/"cases/three.json").read_text())
    plan = plan_rows(case["order"],case["requests"])
    a = [2,5,7]
    known = {'A':a+[13], 'B':[4,2]}
    expect = {k:net(torch.tensor([p])) for k,p in known.items()}
    gold = torch.cat([expect['A'][0][0,-1:],expect['B'][0][0]])
    past = {'A':net(torch.tensor([a]))[1]}
    for code in range(4):
        y,kv = packed(net,plan,past,leak=(code==1))
        if code == 2:
            # A stale physical value, after the current attention completed.
            kv['B'][0][1][0,0,0,0] += 1
        if code == 3:
            y[1,2] = float('nan')
        last = [int(y[i].argmax()) for i in plan["next"].values()]
        yield code, last, y, kv, gold, expect, net, known


def run(reveal):
    for code,ids,y,kv,gold,expect,net,known in reports():
        print("case",code,"last ids",ids)
        if not reveal:
            continue
        rows = [difference(s,t) for s,t in zip(y,gold,strict=True)]
        print("  max by row",rows, "log p(2|4)",round(float(y[1].log_softmax(-1)[2]),8))
        bad = []
        for n in known:
            for l,(pair,ref) in enumerate(zip(kv[n],expect[n][1],strict=True)):
                for part,x,r in zip("KV",pair,ref,strict=True):
                    d = difference(x,r)
                    if d != 0:
                        bad.append([n,l,part,d])
        print("  bad cache",bad)
        with torch.no_grad():
            observed = net(torch.tensor([[5]]),kv['B'])[0][0,-1]
            expected = net(torch.tensor([known['B']+[5]]))[0][0,-1]
        follow = difference(observed,expected)
        print("  B plus 5",follow)
        if code == 0:
            error(y,gold,"all rows")
            assert not bad and follow == 0
        if code == 1:
            assert rows[1] > 1e-5 and rows[0] == rows[2] == follow == 0 and not bad
        if code == 2:
            assert rows == [0,0,0] and bad == [['B',0,'V',1.0]] and follow > 1e-6
        if code == 3:
            # Built-in max will silently retain its finite first argument.
            assert max(0.,float((y-gold).abs().max())) == 0
            try:
                error(y,gold,"all rows")
            except ValueError:
                pass
            else:
                raise AssertionError("accepted NaN")


if __name__=='__main__':
    run('--reveal' in sys.argv)
