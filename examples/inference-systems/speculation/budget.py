"""Expected progress, row budgets and a proposal-dependent scheduling error."""
from fractions import Fraction as F
from itertools import accumulate,product
from operator import mul

RATES = ((F(7,8),F(3,4)),(F(3,4),F(1,2)))  # current order B,A
TIME = (2,3,5)


def allocate(rates, total):
    if not len(rates)<=total<=sum(len(c)+1 for c in rates):
        raise ValueError("invalid total")
    events=[(-mass,i,j) for i,row in enumerate(rates) for j,mass in enumerate(accumulate(row,mul))]
    rows=[1]*len(rates)
    for _,i,j in sorted(events)[:total-len(rows)]:
        assert rows[i]==1+j
        rows[i]+=1
    return tuple(rows)


def reward(rates, plan):
    return sum(1+sum(accumulate(row[:n-1],mul)) for row,n in zip(rates,plan,strict=True))


def options(rates):
    return list(product(*(range(1,len(row)+2) for row in rates)))


def throughput(plan, times=TIME, extra=0):
    return reward(RATES,plan)/(times[(sum(plan)-1)//2]+extra*(plan[0]-1))


def counterexample():
    # Draft A,B with equal chance. Target A has mass 3/4.
    # The second confidence sees the first draft. Costs are chosen for this example.
    # Use the SAME first proposal law and define conditional second rows.
    # Draft always proposes C next. Target gives it 0.8 after A and 0.2 after B.
    q=(F(1,2),F(1,2))
    p=(F(3,4),F(1,4))
    second=(F(4,5),F(1,5))
    kept=[min(a,b) for a,b in zip(q,p)]
    actual=sum(x*y for x,y in zip(kept,second))
    predicted=sum(kept)*sum(x*y for x,y in zip(q,second))
    assert actual==F(9,20) and predicted==F(3,8)
    print("given first accepted",actual/sum(kept),"joint",actual,"naive average",predicted)
    out=[F(0),F(0)]
    for i,c in enumerate(second):
        score=(1,F(7,4)*F(11,20),(1+F(3,4)*(1+c))*F(1,2))
        best=score.index(max(score))
        early=0
        for j in (1,2):
            if score[j]<=score[early]:
                break
            early=j
        print("AB"[i],"projected rates",score,"retrospective",best,"early",early)
        for n,take in enumerate((best,early)):
            # Only A can be drawn on a first rejection in this example.
            out[n]+=((kept[i] if i==0 else 0)+(q[i]-kept[i]) if take else q[i]*p[0])
    assert out==[F(7,8),F(3,4)]
    print("retrospective P(A)",out[0],"stop at first decline",out[1])


if __name__=="__main__":
    for x in product((F(0),F(1,2),F(1)),repeat=4):
        rates=(x[:2],x[2:])
        for total in range(2,7):
            oracle=max((p for p in options(rates) if sum(p)==total),key=lambda p:(reward(rates,p),p))
            assert allocate(rates,total)==oracle
            # A changed second confidence can disclose its own first draft.
            # It must never change whether the FIRST draft gets a slot.
            for i in (0,1):
                altered=list(rates)
                next_rate={0:F(1,2), F(1,2):F(1), 1:F(0)}[rates[i][1]]
                assert next_rate!=rates[i][1]
                altered[i]=(rates[i][0],next_rate)
                assert (allocate(altered,total)[i]>=2)==(oracle[i]>=2)
    print("checked",81*5,"first-slot comparisons",81*5*2)
    for total in (2,4,6):
        p=allocate(RATES,total)
        print(total,p,reward(RATES,p),throughput(p),throughput(p,(2,4,5)))
    previous=(RATES[1],RATES[0])  # A, B
    current=tuple(previous[i] if i>=0 else (0,0) for i in (1,0,-1))
    rows=allocate(current,6)
    assert rows==(3,2,1)
    print("fresh and remapped",rows,"with padding",list(accumulate((*rows,1))))
    print("tie",allocate(((F(1,2),)*2,)*2+((0,0),),4))
    for fee in (0,F(3,4)):
        best=max(options(RATES),key=lambda p:throughput(p,extra=fee))
        print("B surcharge",fee,best,throughput(best,extra=fee))
    print("recent A changed",allocate((RATES[0],(F(1,4),F(1,2))),4))
    counterexample()
