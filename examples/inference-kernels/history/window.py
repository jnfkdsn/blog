"""Check which old rows disappear when a batch is written before it is read."""


def batch(length, m, w):
    ring = [None]*w
    for j in range(max(0,length-w),length):
        ring[j%w] = j
    after = ring.copy()
    for j in range(length,length+m):
        after[j%w] = j
    unsafe = []
    prefix = list(range(max(0,length-w+1),length))
    # Each new input has an independent source row. Count old rows at risk only.
    for t in range(length,length+m):
        wanted = list(range(max(0,t-w+1),t+1))
        bad = [j for j in wanted if j<length and after[j%w]!=j]
        unsafe.append(bad)
        piece = [ring[j%w] for j in prefix] + list(range(length,t+1))
        assert piece[-w:] == wanted
    expected = len(set(j for bad in unsafe for j in bad))
    a = max(0,length-w+1)
    b = min(length,length+m-w)
    assert expected==max(0,b-a)
    return ring, after, unsafe


if __name__=='__main__':
    print('before, after, missing by query',batch(6,3,5))
    for w in range(1,18):
        for length in range(40):
            for m in range(1,24):
                batch(length,m,w)
    print('15640 ranges checked')
