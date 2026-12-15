"""Enumerate legal operation completions in a three-tile, three-pipe model."""
def schedules(slots, release):
    nodes=[(p,i) for i in range(3) for p in 'LVS']
    deps={node:set() for node in nodes}
    for i in range(3):
        deps['V',i].add(('L',i))
        deps['S',i].add(('V',i))
        for p in 'LVS':
            if i: deps[p,i].add((p,i-1))
        if release and i>=slots: deps['L',i].add(('S',i-slots))
    def visit(order,done):
        if len(done)==len(nodes):
            yield order
        for n in nodes:
            if n not in done and deps[n]<=done:
                yield from visit(order+[n],done|{n})
    yield from visit([],set())


def run(order, slots):
    ub=[None]*slots
    out=[]
    for pipe,i in order:
        j=i%slots
        if pipe=='L': ub[j]=i+1
        if pipe=='V': ub[j]+=10
        if pipe=='S': out.append(ub[j])
    return out


if __name__=="__main__":
    for slots in (1,2,3):
        for release in (False,True):
            orders=list(schedules(slots,release))
            wrong=[o for o in orders if run(o,slots)!=[11,12,13]]
            assert bool(wrong)==(slots<3 and not release)
            print(slots,release,len(orders),len(wrong))
