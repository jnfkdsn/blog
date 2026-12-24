"""Beam pruning with separate completed outputs. Joint path masses are fixtures."""
from fractions import Fraction as F
from math import log, exp


def top(masses, k):
    if not masses or any(m<=0 for m in masses) or sum(masses)!=1 or len(masses)%2:
        raise ValueError('expected normalized pairs')
    parents=[sum(masses[i:i+2]) for i in range(0,len(masses),2)]
    rows=sorted(range(len(parents)),key=lambda i:(-parents[i],i))[:k]
    # Each stored parent score is log prefix probability. Row values are conditional.
    candidates=[]
    for i in rows:
        for j in range(2):
            m=masses[2*i+j]
            score=log(parents[i])+log(m/parents[i])
            assert abs(exp(score)-float(m))<1e-12
            candidates.append((score,i,j))
    # Use exact masses to break floating ties in the fixture.
    return [(i,j) for _,i,j in sorted(candidates,key=lambda r:
            (-masses[2*r[1]+r[2]],r[1],r[2]))[:k]]


def stopping():
    # Continuations with total length 4 include EOS as the last token.
    # The only first actions are EOS (.45), a (.4), b (.15).
    done,alive=log(.45),log(.4)
    print('scores',*[round(x,5) for x in [done,alive,alive/4,log(.4*.95**3)/4]])
    assert done>alive and log(.4*.95**3)/4>done
    for n in range(1,13):
        for t in range(1,n+1):
            for r in (0,.1,.5):
                for length in range(t,n+1):
                    raw=alive+(length-t)*log(.95)
                    assert raw/length <= alive/n + 1e-12
                    assert raw+r*min(length,6) <= alive+r*min(n,6)+1e-12
    print('length and reward bounds OK')


if __name__=='__main__':
    for row in [(30,25,44,1),(45,35,15,5),(1,3,3,1),(20,20,19,16,24,1)]:
        masses=[F(x,sum(row)) for x in row]
        for width in [1,2,3]:
            keep=top(masses,width)
            print(row,width,[chr(65+i)+str(j) for i,j in keep],[i for i,_ in keep])
    stopping()

# Variable length, fixed width for live paths. '_' is the stop symbol.
def edges(prefix):
    if not prefix:
        return {'_':.45,'a':.4,'b':.15}
    if prefix in ('a','ax'):
        return {'x':.95,'_':.05}
    if prefix=='axx':
        return {'_':.95,'x':.05}  # unfinished at the limit counts as failure
    if prefix=='b':
        return {'_':1.}
    raise AssertionError(prefix)


def decode(objective,width,early=True,limit=4):
    def rank(item):
        path,value=item
        return (-objective(value,len(path)),path)
    live=[('',0.)]
    done=[]
    counts=[]
    for step in range(1,limit+1):
        counts.append(len(live))
        next_live=[]
        for s,value in live:
            row=edges(s)
            assert abs(sum(row.values())-1.)<1e-9
            for x,p in row.items():
                (done if x=='_' else next_live).append((s+x,value+log(p)))
        live=sorted(next_live,key=rank)[:width]
        done.sort(key=rank)
        # All three objectives below are nondecreasing in length at fixed logp.
        if early and done and all(-rank(done[0])[0]>objective(v,limit) for _,v in live):
            break
        if not live:
            break
    if not done:
        return None,counts
    return done[0][0],counts


if __name__=='__main__':
    for f in (lambda v,n:v,lambda v,n:v/n,lambda v,n:v+.1*min(n,6)):
        best,counts=decode(f,2)
        assert best==decode(f,100,False)[0]
        print('best',best,'rounds',len(counts),'rows per round',counts,'total rows',sum(counts))
