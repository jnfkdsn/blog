"""Inspect the same schedule under two delivery contracts. All times are illustrative."""
import argparse

from allocation import groups, plan, measure, fit, priority, COST, SIZE, NUM
from tasks import records, pick, passes


def replay(group, method, budget, deadline):
    block = groups(records("test"))[group-1]
    table = fit(records("fit"))
    param = {"fixed":budget, "gain":.03, "threshold":-4., "rotate":-2.}[method]
    name = "threshold" if method=="rotate" else method
    # The policy chooses without knowing the future interrupt time or the grades.
    order, done = plan(block, table, name, param, SIZE*budget)
    print("group",group,method,"budget",SIZE*budget,"cutoff",deadline)
    print("time task factors try new -> selected logp pass priority after update")
    n = [0]*SIZE
    for slot,i in enumerate(order,1):
        if slot*COST > deadline:
            elapsed = deadline-(slot-1)*COST
            if elapsed:
                print("interrupted task",i,"after",elapsed,"ticks, not yet checked")
            break
        x = block[i]
        n[i] += 1
        paths = x["paths"][:n[i]]
        c = pick(x, paths)
        checked = passes(x,c)
        v = priority(name,param,n[i],checked,c["logp"],table)
        status = "stop" if v is None else f"{v:.4f}"
        print(slot*COST,i,tuple(x["factors"]),n[i],paths[-1]["answer"],"->",
              c["answer"],round(c["logp"],4),checked,status)
    for fallback in (False,True):
        result = measure(block,order,done,deadline,fallback)
        assert result["counts"]==n
        print("fallback",fallback,result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",type=int,choices=range(1,33),default=10)
    parser.add_argument("--method",choices=("fixed","threshold","rotate","gain"),default="gain")
    parser.add_argument("--budget",type=int,choices=range(1,NUM+1),default=3)
    parser.add_argument("--deadline",type=int,default=98)
    args = parser.parse_args()
    if args.deadline<0:
        parser.error("deadline must be nonnegative")
    replay(**vars(args))
