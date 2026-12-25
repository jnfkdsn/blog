"""A record with missing observations. --reveal prints the additional probes."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.mini import build, packed
from engine.rows import plan_rows
from checks.numeric import error


@dataclass(frozen=True)
class Check:
    passed: bool
    maximum: float

    def display(self):
        # Rounding is allowed here only, after the verdict.
        return float(f"{self.maximum:.9g}") if math.isfinite(self.maximum) else "nonfinite"


def compare(x, y, label):
    if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
        raise ValueError(f"incompatible tensors for {label}")
    try:
        return Check(True, error(x, y, label, atol=1e-12, rtol=0))
    except ValueError:  # nonfinite input
        return Check(False, float("nan"))
    except AssertionError:  # numeric mismatch, retained for diagnosis
        return Check(False, float((x-y).abs().max()))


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
    for code in range(5):
        y,kv = packed(net,plan,past,leak=(code==1))
        if code in (2,4):
            # A stale physical value, after the current attention completed.
            kv['B'][0][1][0,0,0,0] += 1 if code==2 else 1e-10
        if code == 3:
            y[1,2] = float('nan')
        last = [int(y[i].argmax()) for i in plan["next"].values()]
        yield code, last, y, kv, gold, expect, net, known


def run(reveal):
    for code,ids,y,kv,gold,expect,net,known in reports():
        print("case",code,"last ids",ids)
        if not reveal:
            continue
        rows = [compare(s,t,f"row {i}") for i,(s,t) in enumerate(zip(y,gold,strict=True))]
        bad = {}
        assert kv.keys() == known.keys()
        for n in known:
            for layer,(pair,ref) in enumerate(zip(kv[n],expect[n][1],strict=True)):
                for part,x,r in zip("KV",pair,ref,strict=True):
                    key = (n,layer,part)
                    check = compare(x,r,str(key))
                    if not check.passed:
                        bad[key] = check
        with torch.no_grad():
            observed = net(torch.tensor([[5]]),kv['B'])[0][0,-1]
            expected = net(torch.tensor([known['B']+[5]]))[0][0,-1]
        follow = compare(observed,expected,"B plus 5")
        print("  max by row",[c.display() for c in rows],
              "log p(2|4)",round(float(y[1].log_softmax(-1)[2]),8))
        print("  bad cache",[[*k,c.display()] for k,c in bad.items()])
        print("  B plus 5",follow.display(),"pass",follow.passed)

        assert ids == [9,5]
        assert [i for i,c in enumerate(rows) if not c.passed] == ([1] if code in (1,3) else [])
        key = ('B',0,'V')
        assert set(bad) == ({key} if code in (2,4) else set()), bad
        if code == 1:
            assert rows[1].maximum > 1e-5
        if code == 2:
            assert bad[key].maximum == 1 and follow.maximum > 1e-6
        if code == 3:
            # Built-in max silently retains its finite first argument.
            assert max(0.,float((y-gold).abs().max())) == 0
            assert torch.isnan(y[1,2])
        if code == 4:
            raw = bad[key].maximum
            assert raw > 1e-12 and round(raw,9) == 0  # the old false negative
        assert follow.passed == (code not in (2,4)), follow


if __name__=='__main__':
    run('--reveal' in sys.argv)
