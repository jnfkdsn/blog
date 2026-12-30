"""Build a finite choice of implementations for one verified linear region."""
from dataclasses import dataclass

from reference.scalar import shapes


class Unsupported(ValueError):
    """A legal MT program outside this candidate's domain."""


@dataclass(frozen=True)
class Region:
    m: int
    k: int
    n: int
    results: tuple

    @property
    def threads(self):
        return max(8, 1 << (self.n-1).bit_length())

    def sizes(self):
        return dict(X=4*self.m*self.k, W=4*self.k*self.n, b=4*self.n,
                    C=4*self.m*self.n, Y=4*self.m*self.n)


def recognize(graph):
    shapes(graph)  # malformed input is never a target miss
    expected = [("mt.matmul", [0,1]), ("mt.bias_add", [3,2]), ("mt.relu", [4])]
    if len(graph["inputs"]) != 3 or [
            (s["op"],s["args"]) for s in graph["steps"]] != expected:
        raise Unsupported("need X,W,b -> matmul -> bias_add -> relu")
    names = {3:"C", 5:"Y"}
    if 5 not in graph["returns"] or any(i not in names for i in graph["returns"]):
        raise Unsupported("need Y, optional C; cannot expose the bias sum")
    m, k = graph["inputs"][0]
    n = graph["inputs"][1][1]
    return Region(m, k, n, tuple(names[i] for i in graph["returns"]))


def query(r, target):
    """Static capability only. The deployment machine checks the actual device."""
    if target not in ("cpu", "split", "cuda"):
        raise ValueError("unknown target")
    if r.m > 65535 or r.n > 256 or r.k > 4096:
        return "outside compiled row family: M<=65535, N<=256, K<=4096"
    if target == "cuda" and r.k > 256:
        return "ordered device dot restricted to K<=256"
    return None


def transfer_cost(nbytes):
    """One explicit copy, including its fixed launch charge."""
    return 32 + nbytes/16


def schedule(r, target):
    reason = query(r, target)
    if reason:
        raise Unsupported(reason)
    sizes = r.sizes()
    gpu = target == "cuda"
    up = {"cuda": ["X","W","b"], "split": ["C","b"], "cpu": []}[target]
    down = ([] if target == "cpu" else
            ["Y"] + (["C"] if gpu and "C" in r.results else []))
    # This model charges a single cold request, never overlapping work.
    dot = r.m*r.n*r.k
    post = r.m*r.n
    wire = sum(transfer_cost(sizes[x]) for x in up+down)
    work = (24 + dot/16 if gpu else dot) + (
        24 + post/4 if target != "cpu" else 2*post)
    return dict(route=target, dot="cuda" if gpu else "cpu",
                post="cpu" if target=="cpu" else "cuda", upload=up, download=down,
                wire_bytes=sum(sizes[x] for x in up+down),
                device_bytes=sum(sizes[x] for x in (["X","W","C","b","Y"] if gpu
                                 else ["C","b","Y"] if up else [])),
                compute=work, transfer=wire, score=work+wire)


def candidates(r):
    ok, refused = [], {}
    for target in ("cpu", "split", "cuda"):
        reason = query(r, target)
        if reason:
            refused[target] = reason
        else:
            ok.append(schedule(r,target))
    return sorted(ok, key=lambda x:x["score"]), refused
