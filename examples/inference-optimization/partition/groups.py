"""Probe only the vLLM 0.11.2 metadata helper. No engine or GPU forward."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import vllm
from vllm.v1.attention.backends.utils import split_decodes_and_prefills


def case(ptr):
    lengths = [b-a for a,b in zip(ptr,ptr[1:])]
    assert min(lengths)>0 and lengths==sorted(lengths)
    m = SimpleNamespace(query_start_loc_cpu=torch.tensor(ptr,dtype=torch.int32),
                        num_reqs=len(lengths), num_actual_tokens=ptr[-1],
                        max_query_len=max(lengths))
    nd,np,td,tp = split_decodes_and_prefills(m,decode_threshold=1,require_uniform=True)
    assert nd==lengths.count(1) and td==nd
    rel = [v-ptr[nd] for v in ptr[nd:]] if np else []
    print(ptr,(nd,np,td,tp),rel)
    return dict(ptr=ptr, split=[nd,np,td,tp],prefill_local=rel)


if __name__=="__main__":
    folder = Path(os.environ.get("RUN_DIR","runs/partition"))
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"groups.json").open("x") as out:
        json.dump(dict(vllm=vllm.__version__, torch=torch.__version__,
                       data=[case(p) for p in [[0,1,2,3,4],[0,1,4],[0,2,4]]]),out,indent=2)
        out.write("\n")
