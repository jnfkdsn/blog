"""Record the actual Python/native compiler identities without using a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,default=ROOT/'upstream/triton-3.8.0')
p.add_argument('--triton-opt',type=Path,default=ROOT/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
p.add_argument('--out',type=Path,default=HERE.parent/'runs/tooling/environment.json')
a=p.parse_args()
import triton
import torch
from triton._C import libtriton
package=Path(triton.__file__).parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(*args):return subprocess.check_output(list(map(str,args)),text=True).strip()
files=['runtime/jit.py','runtime/autotuner.py','compiler/compiler.py','compiler/code_generator.py','language/core.py','language/semantic.py','backends/nvidia/compiler.py','backends/nvidia/driver.py','backends/amd/compiler.py']
comparisons=[]
for rel in files:
 if rel.startswith('backends/'):
  _,backend,name=rel.split('/');source=a.source/'third_party'/backend/'backend'/name
 else:source=a.source/'python/triton'/rel
 comparisons.append({'file':rel,'identical':source.read_bytes()==(package/rel).read_bytes(),'installed_sha256':sha(package/rel)})
cache=a.triton_opt.parent.parent/'CMakeCache.txt';config={}
if cache.exists():
 for line in cache.read_text().splitlines():
  if line.startswith(('CMAKE_BUILD_TYPE:','CMAKE_C_COMPILER:','CMAKE_CXX_COMPILER:','TRITON_BUILD_PYTHON_MODULE:','TRITON_CODEGEN_BACKENDS:','LLVM_DIR:')):
   name,value=line.split('=',1);config[name.split(':')[0]]=value
report={'python':platform.python_version(),'executable':sys.executable,'triton':triton.__version__,'pytorch':torch.__version__,'package':str(package),
        'extension':str(libtriton.__file__),'extension_sha256':sha(Path(libtriton.__file__)),
        'source_commit':run('git','-C',a.source,'rev-parse','HEAD'),'source_clean':not run('git','-C',a.source,'status','--porcelain'),
        'python_source_comparison':comparisons,'llvm_dependency':json.loads((a.source/'cmake/llvm-info.json').read_text())['llvm_hash'],
        'native_tool':str(a.triton_opt.resolve()),'native_sha256':sha(a.triton_opt),'native_version':run(a.triton_opt,'--version'),
        'native_config':config,'gpu_accessed':False}
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
print('Python',report['python'],'Triton',report['triton'],'matching Python files',sum(c['identical'] for c in comparisons),'/',len(comparisons));print('Native:',a.triton_opt);print('Saved:',a.out)
