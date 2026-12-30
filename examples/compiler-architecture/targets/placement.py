"""Cold serial plans, then a binary cut with one copy per value and direction."""
from collections import defaultdict, deque
from itertools import product


def linear(pair=False, resident=False):
    sizes = dict(X=24, W=60, b=20, C=40, Y=40)
    for route, compute in [("CPU",28), ("split",17), ("GPU",3)]:
        up = {"GPU":"XWb","split":"Cb","CPU":""}[route]
        if resident:
            up = up.replace("W","")   # W also remains available on host
        down = ("Y" if up else "")+("C" if route=="GPU" and pair else "")
        size = sum(sizes[v] for v in up+down)
        cost = compute + 2*len(up+down) + size/10
        yield route, up, down, size, cost


def score(side, work, data):
    """0 is host. data rows are (producer, readers, up, down)."""
    side = {**side, "host":0, "gpu":1}
    total = sum(row[side[node]] for node,row in work.items())
    for p,users,up,down in data:
        if any(side[p]!=side[v] for v in users):
            total += down if side[p] else up
    return total


def freeze(data):
    # Both the outer list and an individual fan-out can be one-shot iterators.
    return tuple((p,tuple(users),up,down) for p,users,up,down in data)


def cut(work, data):
    """One directed edge pays only for an arc from the source side to the sink side."""
    data = freeze(data)
    graph = defaultdict(lambda:defaultdict(int))
    def edge(u,v,c):
        graph[u][v] += c
        graph[v][u] += 0

    big = 1+sum(a+b for a,b in work.values())+sum(a+b for _,_,a,b in data)
    for node,(cpu,gpu) in work.items():
        edge("host",node,gpu)
        edge(node,"gpu",cpu)
    for i,(p,users,up,down) in enumerate(data):
        first, second = ("up",i), ("down",i)
        edge(p,first,up)
        edge(second,p,down)
        for v in users:
            edge(first,v,big)
            edge(v,second,big)

    # Edmonds-Karp. Reverse capacities allow an earlier path to be rerouted.
    total = 0
    while True:
        parent = {"host":None}
        queue = deque(["host"])
        while queue and "gpu" not in parent:
            u = queue.popleft()
            for v,c in graph[u].items():
                if c and v not in parent:
                    parent[v] = u
                    queue.append(v)
        if "gpu" not in parent:
            return total,{u:int(u not in parent) for u in work}
        v = "gpu"
        path = []
        while v!="host":
            u = parent[v]
            path.append((u,v))
            v = u
        step = min(graph[u][v] for u,v in path)
        for u,v in path:
            graph[u][v] -= step
            graph[v][u] += step
        total += step


WORK = {"P":(10,3),"Q":(7,2)}
DATA = [("host","PQ",6,6),("P",["host"],2,2),("Q",["host"],2,2)]


def compare(work,data):
    data = freeze(data)
    expected = [(score(dict(zip(work,s)),work,data),s)
                for s in product((0,1),repeat=len(work))]
    cost, assignment = cut(work,data)
    assert cost == min(expected)[0] == score(assignment,work,data)
    return expected,(cost,assignment)


if __name__=="__main__":
    for pair,resident in product((False,True),repeat=2):
        print("outputs","C,Y" if pair else "Y","W on both" if resident else "W host")
        for route,up,down,size,total in linear(pair,resident):
            print(route,up or "-",down or "-",size,total)
    reference = compare(WORK,DATA)
    print("shared copy",reference)
    assert compare(WORK,iter(DATA)) == reference
    assert compare(WORK,((p,iter(users),a,b) for p,users,a,b in DATA)) == reference
    assert cut(WORK,iter(DATA)) == reference[1]
    print("charge per edge",compare(WORK,[
        ("host","P",6,6),("host","Q",6,6),*DATA[1:]]))
    # Check both directions and an unfixed producer.
    for u,d,c,g in product(range(5),repeat=4):
        compare({"H":(c,g),**WORK},[("H","PQ",u,d),*DATA[1:]])
    print("625 movable producer comparisons OK")
