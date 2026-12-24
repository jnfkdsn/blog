"""Nested brackets with two interpretations of '?'. EOS consumes a token."""
from functools import lru_cache
from itertools import product
from collections import defaultdict, Counter

TOKENS=('(',')','[',']','?',')]',')(','[]')
EOS='<eos>'
ROOT=frozenset({''})  # each string is an immutable stack, last byte on top


@lru_cache(None)
def advance(stacks,token):
    for ch in token:
        updated=set()
        for s in stacks:
            if ch in '(?':
                updated.add(s+')')
            if ch in '[?':
                updated.add(s+']')
            if ch in ')]' and s.endswith(ch):
                updated.add(s[:-1])
        stacks=frozenset(updated)
        if not stacks:
            break
    return stacks


@lru_cache(None)
def mask(stacks,r):
    if not stacks or r<=0:
        return frozenset()
    choices={EOS} if '' in stacks else set()
    if r>1:
        for token in TOKENS:
            if mask(advance(stacks,token),r-1):
                choices.add(token)
    return frozenset(choices)


def complete(text):
    # Independent whole-string test. Expand '?', then cancel matching pairs.
    for options in product('([',repeat=text.count('?')):
        it=iter(options)
        s=''.join(next(it) if c=='?' else c for c in text)
        while '()' in s or '[]' in s:
            s=s.replace('()','').replace('[]','')
        if not s:
            return True
    return False


def check(limit):
    # Collect all next choices from successful paths including the stop.
    expected=defaultdict(set)
    count=Counter()
    for n in range(limit):
        for ids in product(TOKENS,repeat=n):
            if complete(''.join(ids)):
                count[n+1]+=1
                for j,t in enumerate((*ids,EOS)):
                    expected[ids[:j]].add(t)
    total=empty=0
    for n in range(limit+1):
        for ids in product(TOKENS,repeat=n):
            state=ROOT
            for t in ids:
                state=advance(state,t)
            current=mask(state,limit-n)
            assert current==expected.get(ids,set()),(ids,current)
            total+=1
            empty+=not current
    print('limit',limit,'prefixes',total,'empty',empty,'success by length',sorted(count.items()))


if __name__=='__main__':
    for limit in range(6):
        check(limit)
    for ids in [('[','('),('(','('),('?','('),('?',),('?',')'),('?',']')]:
        state=ROOT
        for tok in ids:
            state=advance(state,tok)
        print(ids,sorted(state),'r2',sorted(mask(state,2)),'r3',sorted(mask(state,3)))
    parent=advance(ROOT,'?')
    for child in [')',']','(']:
        branch=advance(parent,child)
        assert branch==advance(ROOT,'?'+child)
        assert parent==advance(ROOT,'?')
        assert advance(parent,']')==ROOT
    a,b=advance(ROOT,'[('),advance(ROOT,'((')
    assert advance(a,')]')==ROOT and not advance(b,')]')
    assert advance(a,')(')==a
    assert mask(a,2)=={')]'} and not mask(b,2) and ')' in mask(b,3)
    print('fork and rollback OK')
