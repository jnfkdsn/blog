"""Copy one installed plan method. Only the width is new. Do not modify site-packages."""
import difflib
import hashlib
import importlib.util
import inspect
import textwrap
from forecast import choose
from fixture import Base, OUT, torch


def decide(owner,qo,kv):
    prop = torch.cuda.get_device_properties(owner.device)
    if (prop.major,prop.minor,prop.multi_processor_count)!=(8,9,24):
        return -1
    if owner._workspace_size < (32<<20) or owner._jit_module is not None:
        return -1
    q = qo.tolist()
    if q != list(range(len(q))):
        return -1
    p = kv.tolist()
    return choose([b-a for a,b in zip(p,p[1:])]) or -1


def trial():
    source = textwrap.dedent(inspect.getsource(Base.plan))
    needle = "        self._max_kv_len = max(kv_lens_arr_host).item()"
    assert source.count(needle)==1
    new = source.replace(needle,needle+"""
        if (fixed_split_size == -1 and not disable_split_kv and not self.is_cuda_graph_enabled
                and self._backend == "fa2" and self._kv_layout == "NHD"
                and (num_qo_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size) == (16,8,128,128,16)
                and max_token_per_sequence is None and seq_lens is None
                and causal and window_left == -1 and pos_encoding_mode == "NONE"
                and custom_mask is None and packed_custom_mask is None and prefix_len_ptr is None
                and not use_fp16_qk_reduction and logits_soft_cap == 0.0
                and q_data_type == kv_data_type == torch.bfloat16):
            fixed_split_size = local_choice(self,qo_indptr_host,paged_kv_indptr_host)
""")
    path = OUT/"candidate_fa2.py"
    path.write_text(new)
    patch = "".join(difflib.unified_diff(source.splitlines(True),new.splitlines(True),
                                          "installed","candidate"))
    (OUT/"candidate.diff").write_text(patch)
    spec = importlib.util.spec_from_file_location("candidate_fa2",path)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__.update({k:v for k,v in Base.plan.__globals__.items() if not k.startswith("__")})
    mod.local_choice = decide
    spec.loader.exec_module(mod)
    cls = type("Candidate",(Base,),{"plan":mod.plan})
    assert inspect.getfile(cls.plan)==str(path)
    digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
    return cls,dict(original=Base.plan.__module__, loaded=cls.plan.__module__,
                    installed=digest(source), edited=digest(new), diff=patch)
