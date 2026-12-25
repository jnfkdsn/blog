"""A bounded JSON language. IDs are vocabulary entries, not re-encoded text."""
from pathlib import Path
from functools import lru_cache
import json
import sys

CHECKPOINT = Path(__file__).resolve().parents[1]/"results/decoding/vocabulary.json"


def documents():
    for phrase in ('你好','他说"好"'):
        for n in (2,7):
            yield json.dumps({"句":phrase,"数":n},ensure_ascii=False,
                             separators=(',',':')).encode('utf-8')


def validate(s):
    item=json.loads(s.decode('utf-8'))
    assert list(item)==['句','数'] and item['句'] in ('你好','他说"好"')
    assert type(item['数']) is int and item['数'] in (2,7)
    assert json.dumps(item,ensure_ascii=False,separators=(',',':')).encode()==s


def load_vocab(folder):
    raw=json.loads((folder/'tokenizer.json').read_text())
    assert raw['decoder']['type']=='ByteLevel'
    base=list(range(33,127))+list(range(161,173))+list(range(174,256))
    chars=base[:]
    visible=len(base)
    for i in range(256):
        if i not in base:
            chars.append(256+len(chars)-visible)
            base.append(i)
    inverse=dict(zip(map(chr,chars),base))
    vocab={i:bytes(inverse[ch] for ch in text) for text,i in raw['model']['vocab'].items()}
    eos=json.loads((folder/'config.json').read_text())['eos_token_id']
    assert eos not in vocab and all(vocab.values())
    assert {bytes([i]) for i in range(256)} <= set(vocab.values())
    return vocab,eos


def machine(words):
    # A deterministic byte automaton. Every state is a distinct byte prefix.
    edges=[{}]
    final=set()
    prefixes=[b'']
    for word in words:
        q=0
        for b in word:
            if b not in edges[q]:
                edges[q][b]=len(edges)
                prefixes.append(prefixes[q]+bytes([b]))
                edges.append({})
            q=edges[q][b]
        final.add(q)
    return edges,final,prefixes


def compile_tokens(words,vocab):
    edges,final,prefixes=machine(words)
    trie={}
    for token,bs in vocab.items():
        node=trie
        for b in bs:
            node=node.setdefault(b,{})
        node.setdefault(None,[]).append(token)
    transitions=[]
    for q in range(len(edges)):
        out={}
        def walk(state,node):
            for token in node.get(None,[]):
                out[token]=state
            for b,dest in edges[state].items():
                if b in node:
                    walk(dest,node[b])
        walk(q,trie)
        transitions.append(out)

    # All token edges strictly increase prefix length in this language.
    @lru_cache(None)
    def distance(q):
        return min(([1] if q in final else [])+
                   [1+distance(j) for j in transitions[q].values()] + [float('inf')])
    return transitions,final,prefixes,distance


def allowed(machine,q,remaining,eos):
    table,final,_,distance=machine
    result={i for i,j in table[q].items() if 1+distance(j)<=remaining}
    if q in final and remaining>=1:
        result.add(eos)
    return result


def verify(vocab,eos,words,limits):
    # Independent reference: match every possible initial substring of each
    # remaining document against a reverse vocabulary, then solve suffix lengths.
    m=compile_tokens(words,vocab)
    table,final,prefixes,dist=m
    by_bytes={}
    for i,bs in vocab.items():
        by_bytes.setdefault(bs,[]).append(i)
    @lru_cache(None)
    def need(tail):
        if not tail:
            return 1
        return min([1+need(tail[j:]) for j in range(1,len(tail)+1)
                    if tail[:j] in by_bytes]+[float('inf')])
    missing=extra=empty=stops=0
    for q,prefix in enumerate(prefixes):
        tails=[w[len(prefix):] for w in words if w.startswith(prefix)]
        assert dist(q)==min(need(t) for t in tails)
        for r in range(limits+1):
            ref=set()
            for t in tails:
                if not t and r>=1:
                    ref.add(eos)
                for j in range(1,len(t)+1):
                    if 1+need(t[j:])<=r:
                        ref.update(by_bytes.get(t[:j],[]))
            found=allowed(m,q,r,eos)
            missing+=len(ref-found)
            extra+=len(found-ref)
            empty+=not found
            stops+=eos in found
    assert missing==extra==0
    print('states',len(prefixes),'budgets',limits+1,'missing extra empty eos',missing,extra,empty,stops)
    print('minimum including EOS',dist(0),'final states',sorted(final))
    return m


def path_counts(word,vocab,limit):
    """Count ID paths for exactly one byte string; EOS consumes the final step."""
    table,final,_,_=compile_tokens([word],vocab)

    @lru_cache(None)
    def count(q,r):
        if r<=0:
            return 0
        # Different token IDs may lead to the same successor. Count every edge.
        return int(q in final)+sum(count(j,r-1) for j in table[q].values())

    # Independent forward DP by byte substrings, without automaton transitions.
    multiplicity={}
    for piece in vocab.values():
        multiplicity[piece]=multiplicity.get(piece,0)+1
    exact=[0]
    layer=[1]+[0]*len(word)
    for r in range(1,limit+1):
        exact.append(layer[-1])  # finish now, using an EOS
        assert sum(exact)==count(0,r)
        layer=[sum(layer[j]*multiplicity.get(word[j:i],0) for j in range(i))
               for i in range(len(word)+1)]
    return exact


def run():
    words=list(documents())
    for w in words:
        validate(w)
    if len(sys.argv)>1:
        vocab,eos=load_vocab(Path(sys.argv[1]))
        table,_,_,_=compile_tokens(words,vocab)
        keep=sorted(set().union(*(set(r) for r in table)))
        info=dict(eos=eos,original=len(vocab),pieces={i:vocab[i].hex() for i in keep})
        if len(sys.argv)>2:
            Path(sys.argv[2]).write_text(json.dumps(info,indent=2)+'\n')
    else:
        info=json.loads(CHECKPOINT.read_text())
        vocab={int(k):bytes.fromhex(v) for k,v in info['pieces'].items()}
        eos=info['eos']
    print('base',info['original'],'used',len(info['pieces']),'EOS',eos)
    m=verify(vocab,eos,words,20)
    print('minimum per document',[compile_tokens([w],vocab)[3](0) for w in words])
    # Reconstruct one shortest successful path for the requested fields.
    goal=words[-1]
    edges,ends,_,need=compile_tokens([goal],vocab)
    q=0
    witness=[]
    while q not in ends:
        x=min(x for x,j in edges[q].items() if 1+need(j)==need(q))
        witness.append(x)
        q=edges[q][x]
    assert b''.join(vocab[i] for i in witness)==goal
    assert len(witness)+1==need(0)
    print('shortest witness',witness+[eos])
    exact=path_counts(goal,vocab,20)
    for r in [10,13,14,20]:
        print('budget',r,'exact',exact[r],'at most',sum(exact[:r+1]))
    for q in [0,2,5,8]:
        print('q',q,'token and cost',sorted((x,1+m[3](j)) for x,j in m[0][q].items()))
    def show(ids):
        return [(i,vocab[i].hex()) for i in sorted(ids)]
    for r in [m[3](0)-1,m[3](0),20]:
        print('start',r,show(allowed(m,0,r,eos)))
    for v in [b'{"',b'{"\xe5',b'{"'+ '句'.encode()]:
        q=m[2].index(v)
        print(v.hex(),show(allowed(m,q,20,eos)))


if __name__=='__main__':
    run()
