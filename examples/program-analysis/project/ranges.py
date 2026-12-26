"""A forward edge analysis on the scalar fragment of scan. Count is bounded."""
from collections import deque
from dataclasses import dataclass

I32 = (-(1<<31),(1<<31)-1)


def read(env,x):
    return (x,x) if type(x) is int else env[x]


def hull(a,b):
    return min(a[0],b[0]),max(a[1],b[1])


def assume(env,left,right,truth):
    """Intersect with left < right or left >= right. None is an infeasible edge."""
    a,b = read(env,left)
    c,d = read(env,right)
    l,r = ((a,min(b,d-1)),(max(c,a+1),d)) if truth else ((max(a,c),b),(c,min(b,d)))
    if l[0]>l[1] or r[0]>r[1]:
        return None
    result = env.copy()
    for x,value in [(left,l),(right,r)]:
        if isinstance(x,str):
            result[x] = value
    return result


@dataclass
class Ranges:
    points: dict
    heads: list
    transfers: int


def ranges(ir,max_count,max_bias):
    """States contain scalar bounds only. Resolve phi operands on incoming edges."""
    incoming = {"A":{"v3":(0,max_count), "v4":(0,max_bias)}}
    pending = deque(["A"])
    points, heads, transfers = {}, [], 0
    while pending:
        block = pending.popleft()
        env = incoming[block].copy()
        transfers += 1
        for name in ir.phis[block]:
            heads.append(env[name])
        conditions = {}
        for pc,row in enumerate(ir.graph[block]):
            op, *args = row
            points[block,pc] = env.copy()
            if op=="set":
                env[args[0]] = read(env,args[1])
            elif op=="add":
                a,b = read(env,args[1])
                c,d = read(env,args[2])
                if a+c<I32[0] or b+d>I32[1]:
                    raise ValueError("need a proof of no overflow")
                env[args[0]] = (a+c,b+d)
            elif op=="lt":
                conditions[args[0]] = args[1:]
            elif op in ("load","invoke","call"):
                env[args[0]] = I32
            elif op=="br":
                x,y = conditions[args[0]]
                outgoing = [(args[1],assume(env,x,y,True)),(args[2],assume(env,x,y,False))]
            elif op=="jump":
                outgoing = [(args[0],env)]
            elif op=="ret":
                outgoing = []
            elif op!="addr":
                raise ValueError(row)
        for dest,state in outgoing:
            if state is None:
                continue
            edge = state.copy()
            for target,operands in ir.phis[dest].items():
                edge[target] = read(state,operands[block])
            old = incoming.get(dest)
            # Drop names not in scope on every incoming path.
            merged = edge if old is None else {k:hull(old[k],edge[k]) for k in old.keys() & edge.keys()}
            if merged!=old:
                incoming[dest] = merged
                if dest not in pending:
                    pending.append(dest)
    return Ranges(points,heads,transfers)


@dataclass(frozen=True)
class Site:
    first: str
    second: str
    again: str
    row: str
    table: str
    index: tuple
    previous: tuple
    payload: tuple
    bias: tuple


def extract(ir,info):
    """Match the two loads and their use in this fixed caller. No general alias claims."""
    ordered = [(b,n,row) for b,code in ir.graph.items() for n,row in enumerate(code)]
    addresses = [(b,n,row) for b,n,row in ordered if row[0]=="addr"]
    (b,i,first),(c,j,second),(d,k,data) = addresses
    a,code = ir.graph[b],ir.graph[c]
    write = code[j-1]
    add = code[j-2]
    old, new = a[i+1][1],code[j+1][1]
    saved = a[i+2][1]
    index = first[3]
    if not (first[2]=="v1" and first[2:]==second[2:] and
            a[i+1]==("load",old,first[1]) and a[i+2]==("set",saved,old)
            and c==d and k==j+2 and add==("add",add[1],index,"v4")
            and write==("invoke",write[1],"put","v2",add[1])
            and code[j+1]==("load",new,second[1]) and data[2:]==("v0",new)
            and [r[0] for _,_,r in ordered if r[0] in ("store","invoke","call")]==["invoke","call"]):
        raise ValueError("unsupported scan body")
    env = info.points[c,j-1]
    if info.points[b,i][index]!=env[index]:
        raise ValueError("expected identical index bounds")
    return Site(first[1],second[1],new,old,data[1],env[index],env[saved],
                env[add[1]],env["v4"])
