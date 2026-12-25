"""Account for the work used to score prefixes before keeping two."""
import json
from tasks import RESULTS, TEMP
from search import expand


def run(k, ranking):
    data = json.loads((RESULTS/"tree.json").read_text())
    a, b = data["factors"]
    r = a % 9 * (b % 9) % 9
    def ok(s):
        return int(s) % 9 == r

    accessed = {}
    def query(nodes):
        for s in nodes:
            assert s not in accessed
            accessed[s] = data["scores"][s]
        return expand(accessed, nodes, TEMP)
    def best(scores, n):
        return sorted(scores, key=lambda s: (-scores[s], s))[:n]

    front = {"":1.}
    for _ in range(2):
        p = query(front)
        front = {s:p[s] for s in best(p,2)}
    p = query(front)
    chosen = best(p,k)
    # Cache these predictions. Do not charge an additional query for the winners.
    future = query({s:1. for s in chosen})
    checked = {s:ok(s) for s in future}
    v = {s:sum(future[s+str(j)] for j in range(10) if checked[s+str(j)]) for s in chosen}
    keys = {s:{"prob":p[s], "value":v[s], "joint":p[s]*v[s]}[ranking] for s in chosen}
    live = best(keys,2)
    leaves = {s:p[s[:-1]]*q for s,q in future.items() if s[:-1] in live}
    win = max(sorted(leaves),key=lambda s:(checked[s],leaves[s]))
    print("read",len(accessed),"residue tests",len(checked),ranking,live,win,win==str(a*b))
    if k==20 and ranking=="value":
        for s in chosen[:4]+["268"]:
            print(s, "prefix", round(p[s],6),"conditional", round(v[s],6),
                  "joint",round(p[s]*v[s],6))
    assert len(accessed)==5+k and len(leaves)==20
    return win


if __name__ == "__main__":
    for k in (2,3,4,20):
        for ranking in ("prob","value","joint"):
            run(k,ranking)
