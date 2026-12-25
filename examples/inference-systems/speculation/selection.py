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


def main():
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
