"""Rebuild the two textbook figures with python3 trace_data.py > results/traces.json."""
import json
from toycc.frontend.automata import NFA, seq, star, MACHINE
from experiments.parsing.lr import Table, EXPR


def traces():
    trial = NFA([("A", "a"), ("LONG", seq("a", star("b"), "c")), ("B", "b")]).dfa().minimize()
    scans = {}
    for text in ("abb", "abbc", "ifx", "if("):
        dfa = trial if text[0] == "a" else MACHINE
        rows = [(0, 0, None)]
        best = dfa.match(text, 0, rows)
        rows.append((rows[-1][0], rows[-1][1], best))
        scans[text] = rows
    t = Table(EXPR, "slr")
    lr = {s: list(t.trace(s)) for s in ("i-i*i", "i-i-i", "i-*i")}
    return dict(scans=scans, lr=lr, items=[list(t.items(i)) for i in range(len(t.states))],
                rules=t.g.rules)


if __name__ == "__main__":
    print(json.dumps(traces(), ensure_ascii=False, indent=1))
