"""Interpreter for the lowered project IR. An invalid unchecked place is a test failure."""
from collections import Counter
from dataclasses import dataclass
from source import View, run

TABLE = (10,20,30)


@dataclass(frozen=True)
class Observation:
    result: object
    events: tuple
    cells: tuple


def arguments(layout,indices,count,bias):
    if (len(indices)!=3 or any(type(i) is not int or not -(1<<31)<=i<1<<31 for i in indices)
            or type(count) is not int or type(bias) is not int or not 0<=count<=3 or not 0<=bias<=2):
        raise ValueError("invalid scan input")
    cells = [8,*indices,8,8,8]
    return cells,(View(list(TABLE),0,3),View(cells,1,3),
                  View(cells,layout.start,layout.length),count,bias)


def model(offset,layout,indices,count,bias):
    cells,_ = arguments(layout,indices,count,bias)
    events = []
    for i in range(count):
        if cells[1+i] not in range(3):
            return Observation(i,tuple(events),tuple(cells))
        if offset>=layout.length:
            return Observation("bounds",tuple(events),tuple(cells))
        cells[layout.start+offset] = i+bias
        row = cells[1+i]
        if row not in range(3):
            return Observation("bounds",tuple(events),tuple(cells))
        events.append(TABLE[row])
    return Observation(count,tuple(events),tuple(cells))


def original(module,layout,indices,count,bias):
    cells,args = arguments(layout,indices,count,bias)
    status,events,_ = run(module,"scan",*args)
    return Observation(status,tuple(events),tuple(cells))


class Bounds(Exception):
    pass


def execute(code,layout,indices,count,bias):
    cells,args = arguments(layout,indices,count,bias)
    events, counters = [], Counter()

    def invoke(name,actual):
        ir = code[name]
        env = {f"v{i}":v for i,v in enumerate(actual)}
        def read(v):
            return env[v] if isinstance(v,str) else v
        pred,block = None,"A"
        while True:
            env.update({v:read(row[pred]) for v,row in ir.phis[block].items()})
            for op,*a in ir.graph[block]:
                counters[op] += 1
                if op=="ret":
                    return read(a[0])
                if op in ("br","jump"):
                    dest = a[0] if op=="jump" else a[1] if read(a[0]) else a[2]
                    pred,block = block,dest
                    break
                if op=="check":
                    if not 0<=read(a[1])<read(a[0]).length:
                        raise Bounds
                elif op=="place":
                    view,i = read(a[1]),read(a[2])
                    # This audit can never report a normal program failure.
                    if not 0<=i<view.length:
                        raise AssertionError(("missing guard",name,block,i))
                    env[a[0]] = (view.cells,view.start+i)
                elif op=="load":
                    mem,k = read(a[1])
                    env[a[0]] = mem[k]
                elif op=="store":
                    mem,k = read(a[0])
                    mem[k] = read(a[1])
                elif op=="set":
                    env[a[0]] = read(a[1])
                elif op=="lt":
                    env[a[0]] = read(a[1])<read(a[2])
                elif op=="add":
                    v = read(a[1])+read(a[2])
                    if not -(1<<31)<=v<1<<31:
                        raise AssertionError("out of the proved arithmetic fragment")
                    env[a[0]] = v
                elif op=="call":
                    env[a[0]] = read(a[1])
                    events.append(env[a[0]])
                elif op=="invoke":
                    env[a[0]] = invoke(a[1],[read(x) for x in a[2:]])
                else:
                    raise ValueError(op)

    try:
        result = invoke("scan",args)
    except Bounds:
        result = "bounds"
    if tuple(args[0].cells)!=TABLE:
        raise AssertionError("unexpected change to the data table")
    return Observation(result,tuple(events),tuple(cells)), counters


def dispatch(contract,optimized,fallback,layout,indices,count,bias):
    chosen = contract.accepts(layout,count,bias)
    return chosen,execute(optimized if chosen else fallback,layout,indices,count,bias)
