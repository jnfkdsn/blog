"""A grammar interpreter for a small JSON subset. Standard library only."""
from functools import lru_cache
from pathlib import Path
from itertools import product
import json

# Alternatives are sequences of one-byte literals and nonterminals.
RULES={'V':('S','O','A','0'), 'S':('"k"',), 'O':('{S:V}',),
       'A':('[VR]',), 'R':(',VR','')}
# A stack is an immutable tuple of (rule, chosen RHS, next position).
# Its last frame is active. A caller is parked immediately AFTER the call.


@lru_cache(None)
def close(configs):
    """Run all calls and returns. Stop each branch at a byte or an empty stack.

    Specific to grammars without recursive calls on a zero-input cycle.
    """
    todo=list(configs)
    seen=set()
    ready=set()
    while todo:
        stack=todo.pop()
        if stack in seen:
            continue
        seen.add(stack)
        if not stack:
            ready.add(stack)
            continue
        name,rhs,i=stack[-1]
        if i==len(rhs):
            todo.append(stack[:-1])
        elif rhs[i] in RULES:
            child=rhs[i]
            caller=stack[:-1]+((name,rhs,i+1),)
            for body in RULES[child]:
                todo.append(caller+((child,body,0),))
        else:
            ready.add(stack)
    return frozenset(ready)


ROOT=close(frozenset({(('Start','V',0),)}))


def advance(state,piece):
    """Try a complete piece without modifying its parent."""
    for byte in piece:
        moved=set()
        for stack in state:
            if stack:
                name,rhs,i=stack[-1]
                if ord(rhs[i])==byte:
                    moved.add(stack[:-1]+((name,rhs,i+1),))
        state=close(frozenset(moved))
        if not state:
            break
    return state


def show(state):
    return [[f"{n} → {r[:i]}·{r[i:]}" for n,r,i in stack[1:]]
            for stack in sorted(state)]


def traces():
    path=Path(__file__).resolve().parents[1]/'results/decoding/vocabulary.json'
    part=bytes.fromhex(json.loads(path.read_text())['pieces']['788'])
    assert part==b'":'
    result={}
    for prefix in (b'{"k',b'["k'):
        start=advance(ROOT,prefix)
        quote=advance(start,part[:1])
        whole=advance(start,part)
        assert whole==advance(quote,part[1:])==advance(ROOT,prefix+part)
        assert bool(whole)==(prefix[:1]==b'{')
        assert () not in whole
        assert advance(start,b'"')==quote  # try another branch from the parent
        result[prefix.decode()]=[show(start),show(quote),show(whole)]
    return result


def reference(data):
    """An independent whole-text recognizer on the test alphabet (no escapes)."""
    def valid(x):
        if isinstance(x,dict):
            return list(x)==['k'] and valid(x['k'])
        if isinstance(x,list):
            return bool(x) and all(map(valid,x))
        return x=='k' or (type(x) is int and x==0)
    try:
        item=json.loads(data)
    except ValueError:
        return False
    # Canonical re-encoding also rejects duplicate keys.
    return valid(item) and json.dumps(item,separators=(',',':')).encode()==data


def check():
    # Start with one- and two-element arrays nested up to two levels.
    samples={b'0',b'"k"'}
    for _ in range(2):
        old=sorted(samples)
        samples.update(b'{"k":'+s+b'}' for s in old)
        samples.update(b'['+b','.join(xs)+b']' for n in [1,2] for xs in product(old,repeat=n))
    samples.update([b'[0,0,0]',b'{"k":[0,{"k":"k"},0]}'])
    cases={b'',b'{"k":0,"k":0}'}
    for s in samples:
        assert reference(s)
        state=ROOT
        for i in range(len(s)+1):
            assert () in advance(state,s[i:])
            assert state==advance(ROOT,s[:i])
            if i<len(s):
                state=advance(state,s[i:i+1])
            cases.add(s[:i]+s[i+1:])
            for c in b'0k[]{}":,':
                cases.add(s[:i]+bytes([c])+s[i:])
    for text in cases:
        assert (() in advance(ROOT,text))==reference(text),text
    return dict(valid_seeds=len(samples),whole_strings=len(cases))


if __name__=='__main__':
    print(json.dumps(dict(stacks=traces(),checks=check()),ensure_ascii=False,indent=2))
