"""A constrained arithmetic search. A state is the sorted multiset of unused cards."""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from random import Random
from string import ascii_uppercase

TARGET = (24,)
LIMIT = 4


@lru_cache(None)
def moves(state):
    # Keep the first witness when two operations produce the same multiset.
    out = {}
    for i,j in combinations(range(len(state)), 2):
        a,b = state[i],state[j]
        left = [v for k,v in enumerate(state) if k not in (i,j)]
        ops = [(a+b, f"{a}+{b}"), (a*b, f"{a}*{b}")]
        if b>a:
            ops.append((b-a,f"{b}-{a}"))
        if b%a == 0:
            ops.append((b//a,f"{b}/{a}"))
        for value,text in ops:
            dest = tuple(sorted(left+[value]))
            out.setdefault(dest, f"{text}={value}")
    return out


@lru_cache(None)
def possible(state):
    # Used only to construct solvable questions and to audit a completed search.
    return state == TARGET or any(possible(child) for child in moves(state))


def puzzles():
    rng = Random(4701)
    roots = []
    for n,size in ((4,24),(5,8)):
        pool = [s for s in combinations_with_replacement(range(1,10),n)
                if len(moves(s))<=26 and possible(s)]
        roots.extend(rng.sample(pool,size))
    return roots


def menu(state):
    rows = list(moves(state))
    Random("cards-"+str(state)).shuffle(rows)
    assert len(rows)<=26
    return dict(zip(ascii_uppercase,rows))


def prompt(state, role):
    base = ("Make 24 using all the cards exactly once. Combine two numbers each step. "
            "Use +, -, *, or exact division. Keep positive integers only.\n"
            f"Cards: {', '.join(map(str,state))}\n")
    if role=="judge":
        return base+"Can these cards still make 24? Reply Yes or No.\nAnswer:", [" Yes"," No"]
    assert role=="propose"
    choices = menu(state)
    lines = [f"{a}. {moves(state)[s]}" for a,s in choices.items()]
    return (base+"Pick the best next step. Reply with its letter.\n"+"\n".join(lines)+"\nAnswer:",
            [" "+a for a in choices])


def propose(state, scores, k):
    assert 1<=k<=LIMIT
    choices = menu(state)
    assert len(choices)==len(scores)
    # The stable sort uses menu order on ties.
    return sorted(zip(choices.values(),scores,strict=True),key=lambda t:-t[1])[:k]
