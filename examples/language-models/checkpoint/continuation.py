"""From original text through two continuations. No chat template. CPU FP32."""
import torch
from transformers import AutoTokenizer
from common import directory, load, IDS, PROMPT, TEXT
from reader import Reader


def pieces(t, ids):
    return [t.decode([i]) for i in ids]


def permutation(reader, original):
    # Exchange 法国 and 巴黎 consistently in the whole alphabet.
    a,b = IDS[0],IDS[4]
    perm = torch.arange(reader.table.size(0))
    perm[a],perm[b] = b,a
    changed_ids = perm[IDS].tolist()
    wrong = reader.forward(changed_ids)[0]
    with torch.no_grad():
        reader.table[[a,b]] = reader.table[[b,a]]
        try:
            out = reader.forward(changed_ids)[0]
        finally:
            reader.table[[a,b]] = reader.table[[b,a]]
    aligned = out[:,perm]
    torch.testing.assert_close(aligned,original)
    print('swap',a,b,'max logit errors: ids only / rows and ids (columns unaligned / aligned)',
          *((t-original).abs().max().item() for t in (wrong,out,aligned)))


def trace_generate(m,t,ids,*,snapshots=None,**kwargs):
    calls = []

    def enter(module, args, kw):
        cache = kw.get('past_key_values')
        calls.append([kw['input_ids'][0].tolist(), kw['cache_position'].tolist(),
                      cache.get_seq_length() if cache is not None else 0])

    def leave(module, args, output):
        if snapshots is not None:
            # generate updates the same cache object. Freeze this call before the next one.
            snapshots.append([(k[0].clone(), v[0].clone()) for k,v in output.past_key_values])
        calls[-1].extend([output.past_key_values.get_seq_length(),output.logits.shape[1]])

    hooks = [m.register_forward_pre_hook(enter, with_kwargs=True),m.register_forward_hook(leave)]
    try:
        x = torch.tensor([ids])
        out = m.generate(x, attention_mask=torch.ones_like(x), pad_token_id=t.pad_token_id,
                         return_dict_in_generate=True, output_logits=True, output_scores=True, **kwargs)
    finally:
        for h in hooks:
            h.remove()
    added = out.sequences[0, len(ids):].tolist()
    print('calls [ids,positions,before,after,logit rows]',calls)
    print('added',added, repr(t.decode(added)))
    assert calls[-1][3] == len(ids)+len(added)-1
    return added,out


@torch.no_grad()
def main():
    path = directory()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    reader, model = Reader(path), load(path)
    print(type(tok).__name__,'vocab, len, max id, rows',tok.vocab_size,len(tok),
          max(tok.get_vocab().values()),reader.table.size(0))
    print('tokenizer BOS EOS PAD model_max_length',tok.bos_token_id,tok.eos_token_id,
          tok.pad_token_id,tok.model_max_length)
    ids = lambda s: tok.encode(s, add_special_tokens=False)
    for s in [PROMPT[:-1], '是', PROMPT, TEXT]:
        print(s, ids(s), pieces(tok,ids(s)))
    prompt = ids(PROMPT)
    assert prompt == IDS[:4] and ids(TEXT) == IDS
    assert tok.encode(PROMPT) == prompt
    print('default encoding',tok.encode(PROMPT),'config BOS',model.config.bos_token_id)
    split = ids('巴') + ids('黎') + ids('。')
    assert tok.decode(split) == tok.decode(IDS[4:]) == '巴黎。'
    print('another path',split,pieces(tok,split))
    full = reader.forward(IDS)[0]
    permutation(reader,full)
    old = ids(PROMPT[:-1])
    new = old + ids('是')
    assert tok.decode(new) == PROMPT
    _, old_cache = reader.forward(old)
    again = [(k[:,:2],v[:,:2]) for k,v in old_cache]
    resumed = reader.forward(prompt[2:],again)[0]
    torch.testing.assert_close(resumed,full[2:4],atol=1e-3,rtol=1e-5)
    for p in [prompt,new]:
        z = reader.forward(p)[0][-1]
        print('prefix', p, 'delta',round((z-full[3]).abs().max().item(),6),
              'P(巴黎)', round(z.softmax(-1)[IDS[4]].item(),7))
    print('retained two rows, suffix error', (resumed-full[2:4]).abs().max().item())
    logits, past = reader.forward(prompt)
    # A prefix hit may have saved the K and V rows, but not the last output.
    # Keep all but the last position, and process that input once more.
    first_three = [(k[:, :-1], v[:, :-1]) for k,v in past]
    last, rebuilt = reader.forward(prompt[-1:], first_three)
    torch.testing.assert_close(last[0], logits[-1], atol=1e-3, rtol=1e-5)
    for ours,theirs in zip(rebuilt,past):
        for a,b in zip(ours,theirs):
            torch.testing.assert_close(a,b,atol=1e-3,rtol=1e-5)
    print('replay last prompt id',prompt[-1],'logits max error',
          (last[0] - logits[-1]).abs().max().item(),'greedy',last[0].argmax().item())
    p = logits[-1].softmax(-1)
    vals, top = p.topk(4)
    print('first top',list(zip(top.tolist(),pieces(tok,top.tolist()),vals.tolist())))
    for a in (IDS[4],top[0].item()):
        next_scores = reader.forward([a],past)[0][-1]
        b = IDS[5]
        prob = next_scores.softmax(-1)[b]
        print('first',a,'P(。|first)',prob.item(),'joint',float(prob*p[a]),
              'next greedy',next_scores.argmax().item())
    print('reference two tokens NLL',float(-full[3:5].log_softmax(-1)[[0,1],IDS[4:]].sum()))
    snapshots = []
    added,gen = trace_generate(model,tok,prompt,snapshots=snapshots,do_sample=False,max_new_tokens=4)
    assert tok.eos_token_id not in added
    assert len(snapshots) == len(added)
    for i, token in enumerate(added):
        assert len(snapshots[i]) == len(past) == model.config.num_hidden_layers
        errors = []
        for layer, (our,actual) in enumerate(zip(past,snapshots[i])):
            for a,b in zip(our,actual):
                assert a.size(1) == len(prompt)+i
                torch.testing.assert_close(a,b,atol=1e-3,rtol=1e-5)
                errors.append((a-b).abs().max().item())
        print('greedy call',i+1,'full KV max error',max(errors))
        torch.testing.assert_close(logits[-1],gen.logits[i][0],atol=1e-3,rtol=1e-5)
        assert token == logits[-1].argmax().item()
        if i+1 < len(added):
            logits,past = reader.forward([token],past)
    stopped,_ = trace_generate(model,tok,prompt,do_sample=False,max_new_tokens=4,
                                eos_token_id=[tok.eos_token_id,added[1]])
    assert stopped == added[:2]
    torch.manual_seed(23)
    sample,res = trace_generate(model,tok,prompt,do_sample=True,temperature=0.8,
                                  top_k=0,top_p=.8,max_new_tokens=1)
    # Check the retained mass using the actual logits sent into the processors.
    raw = res.logits[0][0]
    behavioral = res.scores[0][0].softmax(-1)
    values, ix = (raw/.8).softmax(-1).sort(descending=True)
    n = 1+int((values.cumsum(0)<.8).sum())
    keep = ix[:n]
    expected = torch.zeros_like(raw)
    expected[keep] = values[:n]/values[:n].sum()
    torch.testing.assert_close(expected, behavioral)
    print('top-p count',n,'kept ids',keep.tolist(),'mass',values[:n].sum().item())
    for v in top.tolist():
        print('candidate',v,'model, temperature, behavior',
              raw.softmax(-1)[v].item(),(raw/.8).softmax(-1)[v].item(),behavioral[v].item())
    assert behavioral[sample[0]] > 0


if __name__ == '__main__':
    main()
