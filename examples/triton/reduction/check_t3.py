"""Inspect actual lowering by the supplied native triton-opt, without Python compiler substitution."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXPECTED={'rows_warp':([16,8,4,2,1],0,0),'rows_split':([4,2,1,2,1],64,0),'columns':([16,8],0,0),'rows_local4':([4,2,1],0,0),'rows_integer':([],0,1),'rows_partition_integer':([4,2,1,2,1],64,0),'rows_interleaved':([16,4,1,4,1],64,0)}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--triton-opt',required=True,type=Path);p.add_argument('--out',type=Path,default=HERE.parent/'runs/t3');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 report={'binary_sha256':hashlib.sha256(a.triton_opt.read_bytes()).hexdigest(),'scope':'native LLVM dialect; no device execution','cases':[]}
 for name,(expected,shared,redux) in EXPECTED.items():
  source=HERE.parent/'results/reduction'/name/'input.mlir'
  cmd=[str(a.triton_opt.resolve()),str(source),'--allocate-shared-memory-nv=compute-capability=89 ptx-version=88','--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts','--verify-each']
  proc=subprocess.run(cmd,text=True,capture_output=True,check=True,timeout=90);text=proc.stdout;(a.out/f'{name}.mlir').write_text(text)
  constants={n:int(v) for n,v in re.findall(r'(%\w+) = llvm.mlir.constant\((-?\d+) : i32\)',text)}
  refs=re.findall(r'nvvm.shfl.sync bfly %\w+, %\w+, (%\w+),',text)
  distances=[constants[v] for v in refs]
  actual_shared=int(re.search(r'ttg.shared = (\d+)',text).group(1));actual_redux=text.count('nvvm.redux')
  assert (distances,actual_shared,actual_redux)==(expected,shared,redux),(name,distances,actual_shared,actual_redux)
  report['cases'].append({'case':name,'distances':distances,'shared':actual_shared,'redux':actual_redux,'command':cmd});print(name,distances,actual_shared,actual_redux)
 (a.out/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
