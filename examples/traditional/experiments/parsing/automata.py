"""Longest-match scanning with a rollback example."""
from toycc.frontend.automata import MACHINE, NFA, RULES, scan, seq, star


if __name__ == "__main__":
    nfa = NFA(RULES)
    print("NFA, DFA, minimized (without sink):",
          len(nfa.edges), len(nfa.dfa().rows), len(MACHINE.rows))
    for token in scan("if ifx -> - & &&"):
        print(token)
    trial = NFA([("A", "a"), ("LONG", seq("a", star("b"), "c")), ("B", "b")]).dfa().minimize()
    for s in ("abbc", "abb"):
        steps = []
        print(s, trial.match(s, 0, steps), steps)
