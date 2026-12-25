"""Reconstruct every sampled answer without weights. Never discard duplicate draws."""
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from tasks import grade, passes, pick, records, NUM, TEMP
from allocation import paired


def theory():
    for n in range(1, 9):
        # L < C < H. Two of four equally likely outcomes are correct.
        all_paths = list(product((0,1,1,2), repeat=n))
        hit = F(sum(1 in x for x in all_paths), len(all_paths))
        win = F(sum(max(x)==1 for x in all_paths), len(all_paths))
        assert hit == 1-F(1,2)**n and win == F(3,4)**n-F(1,4)**n
        print("exact", n, hit, win, "copied", F(1,2))
    # Pool estimator against all k-way subsets in expectation.
    for m in range(1, 10):
        for k in range(1, m+1):
            p = F(1, 3)
            avg = sum(comb(m,c) * p**c * (1-p)**(m-c) *
                      (1-F(comb(m-c,k), comb(m,k))) for c in range(m+1))
            assert avg == 1-(1-p)**k


def compare(rows):
    for n in range(1, NUM+1):
        count = [sum(grade(x, c) for c in x["paths"]) for x in rows]
        est = sum(1-F(comb(NUM-j, n),comb(NUM, n)) for j in count)
        distinct = sum(len({c["answer"] for c in x["paths"][:n]}) for x in rows)
        oracle = sum(any(grade(x,c) for c in x["paths"][:n]) for x in rows)
        by = {m:[int(grade(x, pick(x, x["paths"][:n], m))) for x in rows]
              for m in ("score","vote","check")}
        print(n, "distinct", distinct, "coverage", oracle, "subset_est", est,
              {m:sum(v) for m,v in by.items()})
        if n == 8:
            print("check - score", paired([a-b for a,b in zip(by["check"],by["score"])]))
    wrong = [c for x in rows for c in x["paths"] if passes(x,c) and not grade(x,c)]
    print("wrong answers passing residue test",len(wrong))
    for i, x in enumerate(rows):
        p = x["paths"]
        if grade(x, pick(x, p[:7], "vote")) and not grade(x, pick(x, p, "vote")):
            print("lost at 8 (vote)", i, x["factors"], [c["answer"] for c in p])


if __name__ == "__main__":
    theory()
    covered = []
    for temp in (1.15, TEMP):
        print("temperature",temp)
        row = records("fit",temp)[9]
        print(row["factors"], [(c["answer"], round(c["logp"],4), passes(row,c))
                              for c in row["paths"]])
        test = records("test",temp)
        compare(test)
        covered.append({tuple(x["factors"]) for x in test if any(grade(x,c) for c in x["paths"])})
    a,b = covered
    print("both, cool only, hot only, neither",len(a&b),len(a-b),len(b-a),len(test)-len(a|b))
    for x in records("dev"):
        paths = x["paths"]
        if any(grade(x,c) for c in paths) and not grade(x,pick(x,paths)):
            print("dev misrank", x["factors"], [(c["answer"],round(c["logp"],5),passes(x,c))
                                                for c in paths], "selected",pick(x,paths)["answer"])
