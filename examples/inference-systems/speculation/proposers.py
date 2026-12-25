"""Fixed-prefix controls, separate from the timed generation loop."""
import json
import sys
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from pair import TEXT, models

def top(z):
    x=z.double().cpu()
    assert x.ndim==1 and torch.isfinite(x).all()
    order=x.argsort(descending=True,stable=True)[:8]
    return [[int(i),float(x[i])] for i in order]


@torch.inference_mode()
def capture(target,assistant,alternative):
    net,draft,tok,meta=models(target,assistant)
    rows=[]
    # The output projection is tied to the target, with no exit-specific training.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for text in TEXT:
            ids=tok.encode(text,add_special_tokens=False)
            x=torch.tensor([ids],device="cuda")
            a=draft(input_ids=x,use_cache=False,logits_to_keep=1)
            b=net(input_ids=x,use_cache=False,logits_to_keep=1,output_hidden_states=True)
            out={"small":top(a.logits[0,-1]),"full":top(b.logits[0,-1])}
            assert len(b.hidden_states)==29
            for layer in [14,24]:
                h=b.hidden_states[layer][0,-1:]
                out[str(layer)]=top(net.lm_head(net.model.norm(h))[0])
            rows.append(dict(ids=ids,scores=out))
    from tokenizers import Tokenizer
    foreign=Tokenizer.from_file(str(alternative/"tokenizer.json"))
    examples=[]
    for text in [*TEXT,"今天天气真好。","模型推理系统","def sum_list(items):","Hello there!","Hello, world!"]:
        a=tok.encode(text,add_special_tokens=False)
        b=foreign.encode(text,add_special_tokens=False).ids
        assert tok.decode(a)==text==foreign.decode(b)
        examples.append(dict(text=text,target=a,other=b))
    print(json.dumps(dict(meta=meta,rows=rows,tokenizers=examples),indent=2,ensure_ascii=False))


if __name__ == "__main__":
    capture(*map(Path,sys.argv[1:]))
