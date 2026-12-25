"""Post-hoc controls. Keep the high-temperature policy fixed; no refitting."""
from allocation import paired, evaluate, fit, total, groups, plan, measure, BUDGETS
from tasks import records, pick, grade


if __name__ == "__main__":
    cool = records("test", 1.15)
    hot = records("test")
    table = fit(records("fit"))
    for b in BUDGETS:
        outputs = [evaluate(t, table, mode, par, b)
                   for t,mode,par in ((cool,"fixed",None),(cool,"gain",.03),
                                      (hot,"gain",.03),(hot,"threshold",-4.))]
        delta, bounds = paired([x["correct"]-y["correct"]
                                for x,y in zip(outputs[2], outputs[0], strict=True)])
        print(b, [(total(v,"correct"),total(v,"cost")//5) for v in outputs],
              "high gain - low fixed",delta,bounds)
    # At the selected price the two gates coincide on every state.
    assert len(table)==12
    for (_,checked,likely), (delta,n) in table.items():
        assert (delta/n <= .03) == (checked and likely)
    for temp,rows in ((2.5,hot),(1.15,cool)):
        for b in BUDGETS:
            rotate = evaluate(rows,table,"threshold",-2.,b)
            greedy = evaluate(rows,table,"gain",.03,b)
            assert [v["cost"] for v in rotate]==[v["cost"] for v in greedy]
            diffs = [x["correct"]-y["correct"] for x,y in zip(greedy,rotate,strict=True)]
            print("same gate",temp,b,"attempts",total(greedy,"cost")//5,
                  "rotate",total(rotate,"correct"),"gain",total(greedy,"correct"),
                  "changes by group (one-based)", {i:d for i,d in enumerate(diffs,1) if d},
                  "gain - rotate",paired(diffs))
    for split,rows in (("fit",records("fit")),("test",hot)):
        for method in ("check","score","vote"):
            changes = []
            for x in rows:
                p = x["paths"]
                winners = [pick(x,p[:i],method) for i in range(1,len(p)+1)]
                changes.extend(int(grade(x,b))-int(grade(x,a)) for a,b in zip(winners,winners[1:]))
                if x["factors"]==[57,86]:
                    print("57 x 86", method, [(c["answer"],round(c["logp"],4)) for c in winners])
            print(split,method,len(changes),"fixed",changes.count(1),"lost",changes.count(-1))
    for i,g in enumerate(groups(hot)):
        s = []
        for method, arg in (("fixed", 3), ("threshold",-4.), ("gain",.03)):
            order, done = plan(g, table, method, arg, 24)
            x = measure(g, order, done, 98)
            y = measure(g, order, done, 98, True)
            s.append((order,done,x,y))
        if s[2][2]["correct"] < s[2][3]["correct"]:
            print("interrupted group",i)
            for name, row in zip(("fixed","threshold","gain"),s):
                print(name, row)
            break
