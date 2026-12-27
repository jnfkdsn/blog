"""Redistribute full pages, retaining the number of requests, tails, token and page totals."""
from fixture import Plan, Scene, torch, sample_checked, preflight, save, median
from forecast import CASES
from edit_fa2 import trial


if __name__=="__main__":
    with torch.inference_mode():
        preflight(1200)
        rows = {}
        cls = trial()[0]
        orig = CASES["middle"]
        for pages in [[57,57,56,56,56,56],[169,34,34,34,34,33],[300,8,8,8,7,7],[321,2,3,5,3,4]]:
            lengths = [n+16*(p-(n+15)//16) for n,p in zip(orig,pages,strict=True)]
            assert sum(orig)==sum(lengths) and sum(pages)==338
            torch.manual_seed(889)
            s = Scene(lengths)
            a = Plan(s,range(6),{})
            b = Plan(s,range(6),{},cls)
            c = Plan(s,range(6),dict(fixed_split_size=54))
            assert c.desc["width"] == 54 and c.desc["split"]
            refs = [s.oracle(i) for i in range(6)]
            times, checks = sample_checked(dict(auto=a,trial=b,force=c),refs,rounds=21)
            print(lengths,b.desc["width"],{k:median(v) for k,v in times.items()})
            rows[pages[0]] = dict(lengths=lengths,us=times,checks=checks,width=b.desc["width"],
                                  tasks=[p.desc["tasks"] for p in (a,b,c)])
        save("balance",rows=rows)
