"""Coverage is a property of a tree, a path law and a selection rule."""
from fractions import Fraction as F
from itertools import product,combinations


def rank(p):
    w={k:sum(v for x,v in p.items() if x.startswith(k)) for k in ("A","B",*p)}
    return sorted(w,key=lambda k:(-w[k],len(k),k)),w


def scan(p):
    order,w=rank(p)
    answers=[]
    for budget in range(7):
        selected=set(order[:budget])
        def cost(nodes):
            return sum(v*(int(k[0] in nodes)+int(k in nodes)) for k,v in p.items())
        assert all(k[0] in selected for k in selected)
        best=max(cost(s) for s in combinations(order,budget) if all(k[0] in s for k in s))
        assert best==sum(w[k] for k in selected)==cost(selected)
        answers.append(best)
    return answers


def output_value():
    # Root always gives one output. E denotes EOS. Termination and the cap
    # both remove the benefit of having the last token's logits.
    for limit in (2,1):
        for only in ("E","A"):
            hit = extra = F(0)
            for first,prob in (("E",F(3,5)),("A",F(2,5))):
                if first==only:
                    hit += prob
                    if first!="E" and limit>1:
                        extra += prob
            print("limit",limit,"keep",only,"hit",hit,"emitted",1+extra)
    # Nonempty paths stop on E or after two outputs. Check all valid subtrees.
    nodes = ("A","E","AA","AE")
    for a,b in product((F(i,4) for i in range(5)),repeat=2):
        paths = {"AA":a*b,"AE":a*(1-b),"E":1-a}
        weights = {s:sum(p for y,p in paths.items() if y.startswith(s) and len(y)>len(s))
                   for s in nodes}
        order = sorted(nodes,key=lambda s:(-weights[s],len(s),s))
        def count(selected):
            def run(path):
                for i in range(1,len(path)+1):
                    if path[:i] not in selected or i==len(path):
                        return i
            return sum(p*run(y) for y,p in paths.items())
        for size in range(len(nodes)+1):
            best = max(count(v) for v in combinations(nodes,size) if all(z[0] in v for z in v))
            assert best==1+sum(weights[s] for s in order[:size])==count(order[:size])
    print("terminal-aware checks",25*5)


def main():
    output_value()
    half=F(1,2)
    rows=("A0","A1","B0","B1")
    p=dict(zip(rows,[F(x,8) for x in (1,3,3,1)]))
    print("tree",rank(p),"frontier",scan(p))
    for a,b,c in product([F(i,4) for i in range(5)],repeat=3):
        scan(dict(zip(rows,[a*b,a*(1-b),(1-a)*c,(1-a)*(1-c)])))
    print("checked",5**3*7)
    q=dict(zip(rows,[F(x,8) for x in (3,1,1,3)]))
    picked=rank(q)[0][:3]
    print("misrank",picked,"actual",sum(rank(p)[1][k] for k in picked))
    print("independent hit",2*half**2,"coupled acceptance",2*half)
    # Same marginals and mean verification length, different time and emissions.
    tails=[F(3,4),F(3,4)*F(2,3),F(3,4)*F(2,3)*half]
    print("survival",tails,"mean accepted",sum(tails),"unlimited mean emitted",1+sum(tails))
    print("three iid using mean conditional rate",sum(((F(3,4)+F(2,3)+half)/3)**i for i in (1,2,3)))


if __name__=="__main__":
    main()
