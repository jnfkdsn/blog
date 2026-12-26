"""Isolate one launch for Nsight Compute. No event timing here."""
import sys
import torch
from runner import Native, fixture

offset = int(sys.argv[1]) if len(sys.argv)>1 else 0
x,n,ref=fixture(offset,256,[256]*8)
out=torch.full_like(ref,torch.nan)
Native().call(1,x,n,out)
assert torch.equal(out,ref)
print("row_sum",offset,"correct")
