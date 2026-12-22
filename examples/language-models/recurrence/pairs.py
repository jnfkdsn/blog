"""Secondary analysis of cities.py rows. Requires only Python, not the checkpoint."""
from collections import defaultdict
from pathlib import Path
import argparse


def report(table):
    runs = defaultdict(dict)
    for row in table.read_text(encoding="utf-8").splitlines():
        form, pair, side, prompt, target, top, p, q, gap = row.split("\t")
        key = (int(pair), int(side))
        assert key not in runs[form]
        runs[form][key] = (prompt, target, float(gap))
    for name, data in runs.items():
        n = len(data)
        assert n % 2 == 0 and all((i//2, i%2) in data for i in range(n))
        wins = [r[2] > 0 for _, r in sorted(data.items())]
        print(name, "wins", sum(wins), "/", n, "both sides", sum(
            a and b for a,b in zip(wins[::2], wins[1::2])), "/", n//2)
    for a,b in (("rival","stranger"), ("after","before"), ("first","last")):
        assert runs[a].keys() == runs[b].keys()
        higher = jointly = 0
        for key, (text, label, x) in runs[a].items():
            other, y, z = runs[b][key]
            if a == "first":
                assert text.replace("按第一条", "按第三条") == other and label != y
            elif a == "after":
                assert text.replace("今天下雨了。", "") == other.replace("今天下雨了。", "") and label == y
            else:
                assert text.split("。")[:2] == other.split("。")[:2] and label == y
            higher += int(x > z)
            jointly += int(x > 0 and z > 0)
        print(a,b,"joint wins",jointly,"left margin larger",higher,"of",len(runs[a]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", type=Path, default=Path(__file__).parent/"results/city-rows.txt")
    report(parser.parse_args().table)
