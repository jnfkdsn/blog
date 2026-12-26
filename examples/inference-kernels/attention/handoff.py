"""Exact scalar check of the rescaling order. No device or floating-point simulation."""
from fractions import Fraction

def example(path, threshold):
    # One representative row per query tile. S already uses base-2 logarithms.
    for a in (0,1):
        scores=[[(5*j if not a else 9-4*j)+(3*t+a)%7 for t in range(128)] for j in range(3)]
        values=[[1+j*128+t for t in range(128)] for j in range(3)]
        old=None
        scales=[]
        u=den=0
        for j,(s,v) in enumerate(zip(scores,values,strict=True)):
            m=max(s) if old is None or max(s)-old>threshold else old
            scale=Fraction(2)**(old-m) if old is not None else 0
            scales.append(scale)
            p=[Fraction(2)**(x-m) for x in s]
            head=sum(p[t]*v[t] for t in range(96))
            tail=sum(p[t]*v[t] for t in range(96,128))
            den=scale*den+sum(p)
            if path=='late' and j:
                u=scale*(u+head)+tail
            else:
                u=scale*u+head+(0 if path=='lost' and j==2 else tail)
            old=m
        weights=[2**x for s in scores for x in s]
        nums=[v for row in values for v in row]
        exact=Fraction(sum(w*y for w,y in zip(weights,nums,strict=True)),sum(weights))
        yield u/den,exact,scales[1:]


if __name__=='__main__':
    for threshold in (0,8):
        for path,expected in [('correct',[True,True]),('late',[False,True]),('lost',[False,False])]:
            results=list(example(path,threshold))
            checks=[u==target for u,target,_ in results]
            print(threshold,path,'A and B match the full row:',checks)
            for tag,(u,target,scales) in zip('AB',results,strict=True):
                print(tag,'alpha',*scales,'output',round(float(u),6),'reference',round(float(target),6))
            assert checks==expected
