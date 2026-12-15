"""Run canonicalizer/Combine FileCheck tests and record a rejected expectation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--triton-opt',type=Path,default=ROOT/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
p.add_argument('--filecheck',type=Path,default=ROOT/'artifacts/cache/triton-build/llvm/llvm-5f07f818-ubuntu-x64-1/bin/FileCheck')
p.add_argument('--out',type=Path,default=HERE.parent/'runs/tooling/build')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cases=[('canonicalizer',HERE.parent/'fold_offset.mlir',['--canonicalize']),('combine',ROOT/'upstream/triton-3.8.0/test/Triton/combine.mlir',['--canonicalize','--triton-combine'])]
rows=[]
for name,source,flags in cases:
 cmd=[str(a.triton_opt.resolve()),str(source.resolve()),*flags,'--verify-each']
 result=subprocess.run(cmd,check=True,capture_output=True,text=True)
 (a.out/(name+'.mlir')).write_text(result.stdout)
 checked=subprocess.run([str(a.filecheck.resolve()),str(source.resolve())],input=result.stdout,capture_output=True,text=True)
 assert checked.returncode==0,checked.stderr
 rows.append({'case':name,'command':cmd,'filecheck_exit':checked.returncode})
# Valid input with the requested rewrite deliberately not applied must fail its output expectations.
source=HERE.parent/'fold_offset.mlir'
before=subprocess.run([str(a.triton_opt),str(source)],check=True,capture_output=True,text=True)
negative=subprocess.run([str(a.filecheck),str(source)],input=before.stdout,capture_output=True,text=True)
assert negative.returncode!=0
(a.out/'negative_filecheck.txt').write_text(negative.stderr)
report={'tool':str(a.triton_opt.resolve()),'sha256':hashlib.sha256(a.triton_opt.read_bytes()).hexdigest(),'positive':rows,'unchanged_input_rejected_by_expected_output':True,'device_execution':False}
(a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Two native FileCheck tests passed; missing transformation correctly rejected.')
