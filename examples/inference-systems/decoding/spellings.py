"""Chapter 36. Same bytes and same position, three different model histories."""
import json
from math import exp, fsum, isfinite
from pathlib import Path
import sys
from vocabulary import CHECKPOINT, compile_tokens, documents, load_vocab, path_counts

RUN = CHECKPOINT.with_name("spellings.json")
FIELD = json.loads(CHECKPOINT.with_name("model.json").read_text())["field"]
GOAL = list(documents())[-1]


def shortest(vocab, eos):
    """Walk only edges that attain the minimum distance, including EOS."""
    edges, ends, _, need = compile_tokens([GOAL], vocab)

    def walk(q):
        if q in ends:
            yield (eos,)
            return
        for i, j in sorted(edges[q].items()):
            if 1 + need(j) == need(q):
                for suffix in walk(j):
                    yield (i,) + suffix

    paths = list(walk(0))
    assert need(0) == 13 and path_counts(GOAL, vocab, 13)[13] == len(paths) == 3
    return paths


def targets(paths):
    """Share a forward only for exactly equal token prefixes."""
    rows = {}
    for path in paths:
        for pos, token in enumerate(path):
            rows.setdefault(path[:pos], set()).add(token)
    return rows


def capture(directory):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from model import score, load, AutoTokenizer

    net, _, info = load(directory)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    context = tok.encode(FIELD["prompt"], add_special_tokens=False)
    assert context == FIELD["context"]
    paths = shortest(*load_vocab(directory))
    rows = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for prefix, ids in targets(paths).items():
            z = score(net, context + list(prefix))
            # Use all logits in the partition, including tokens outside the grammar.
            rows.append(dict(prefix=prefix, ids=sorted(ids), scores=z[sorted(ids)].tolist(),
                             log_partition=float(z.logsumexp(0))))
    meta = {k: info[k] for k in ("device","revision","torch","cuda","transformers")}
    print(json.dumps(dict(meta=meta, context=context, rows=rows), allow_nan=False, indent=2))


def measure(data):
    vocab_data = json.loads(CHECKPOINT.read_text())
    vocab = {int(i): bytes.fromhex(s) for i, s in vocab_data["pieces"].items()}
    paths = shortest(vocab, vocab_data["eos"])
    assert data["context"] == FIELD["context"]
    original = json.loads(CHECKPOINT.with_name("model.json").read_text())
    assert data["meta"]["revision"] == original["meta"]["revision"]
    expected = targets(paths)
    logp = {}
    for row in data["rows"]:
        prefix = tuple(row["prefix"])
        assert prefix not in logp and row["ids"] == sorted(expected[prefix])
        norm = row["log_partition"]
        assert isfinite(norm) and all(isfinite(z) and z <= norm for z in row["scores"])
        logp[prefix] = {i:z-norm for i,z in zip(row["ids"], row["scores"], strict=True)}
        assert fsum(exp(x) for x in logp[prefix].values()) <= 1 + 1e-12
    assert set(logp) == set(expected)

    def decode(ids):
        return b"".join(vocab[i] for i in ids)

    assert all(decode(p[:-1]) == GOAL for p in paths)
    assert len({p[:6] for p in paths}) == len({p[8:] for p in paths}) == 1
    assert len({p[:8] for p in paths}) == 3 and len({decode(p[:8]) for p in paths}) == 1
    print("model rows", len(logp), "target", GOAL.decode())
    print("prefix", paths[0][:6], "bridge", repr(decode(paths[0][6:8])), "suffix", paths[0][8:])
    values = []
    for path in paths:
        steps = [logp[path[:i]][x] for i,x in enumerate(path)]
        values.append((exp(steps[8]), exp(fsum(steps[8:])), exp(fsum(steps))))
        print(path[6:8], "P(7), P(8), P(EOS) given respective prefixes",
              *(format(exp(steps[i]), ".10g") for i in (6,7,12)))
    mass = fsum(t[2] for t in values)
    print("total probability with EOS", format(mass, ".10g"))
    print("tokens 7-8 | P(next) | P(suffix with EOS) | P(path) | share")
    for path, (nxt,tail,p) in zip(paths,values,strict=True):
        print(path[6:8], *(format(x, ".10g") for x in (nxt,tail,p,p/mass)))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        capture(Path(sys.argv[2]))
    elif len(sys.argv) <= 2:
        measure(json.loads((Path(sys.argv[1]) if len(sys.argv)==2 else RUN).read_text()))
    else:
        raise SystemExit("usage: spellings.py [run.json | --capture MODEL_DIR]")
