"""Reference layout permutation and split-K computation; no device dependency."""
from itertools import product


def index(shape, fmt, row, col):
    rows,cols=shape
    if fmt=='ND': return row*cols+col
    i,r=divmod(row,16)
    j,c=divmod(col,16)
    brick=i*(cols//16)+j if fmt[0]=='Z' else j*(rows//16)+i
    inside=r*16+c if fmt[1]=='Z' else c*16+r
    return 256*brick+inside


def convert(values, shape, src, dst):
    out=[None]*len(values)
    for r,c in product(range(shape[0]),range(shape[1])):
        pos=index(shape,dst,r,c)
        assert out[pos] is None
        out[pos]=values[index(shape,src,r,c)]
    assert None not in out
    return out


if __name__=='__main__':
    for valid_k in (33,47,48):
        m,k,n=32,48,32
        a=[(i*3+j)%19-9 if j<valid_k else 0 for i,j in product(range(m),range(k))]
        b=[(i+3*j)%13-6 if i<valid_k else 0 for i,j in product(range(k),range(n))]
        za=convert(convert(a,(m,k),'ND','NZ'),(m,k),'NZ','ZZ')
        zb=convert(convert(b,(k,n),'ND','NZ'),(k,n),'NZ','ZN')
        d=[0]*(m*n)
        for t in range(0,k,16):
            for i,j in product(range(m),range(n)):
                d[index((m,n),'NZ',i,j)]+=sum(za[index((m,k),'ZZ',i,p)]*zb[index((k,n),'ZN',p,j)] for p in range(t,t+16))
        assert convert(d,(m,n),'NZ','ND')==[sum(a[i*k+p]*b[p*n+j] for p in range(valid_k)) for i,j in product(range(m),range(n))]
        print('valid K',valid_k,'checked',len(d),'outputs')
    for shape,fmt,r,c in [((32,48),'ZZ',9,2),((32,48),'ZZ',25,18),((48,32),'ZN',18,23)]:
        print((r,c),[2*index(shape,f,r,c) for f in ['ND','NZ',fmt]])
