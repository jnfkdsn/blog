"""Capture a type error, a successful Pass trace, and a legal non-rewrite."""
import argparse
import json
from pathlib import Path
import re
import subprocess
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--triton-opt',type=Path,default=ROOT/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt');p.add_argument('--out',type=Path,default=HERE.parent/'runs/tooling/debug');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
bad=(HERE.parent/'fold_offset.mlir').read_text().replace('%offset = arith.addi %id, %zero : i32','%offset = arith.addi %id, %zero : i64')
(a.out/'invalid.mlir').write_text(bad)
cmd=[str(a.triton_opt),str(a.out/'invalid.mlir'),'--canonicalize','--verify-each']
failure=subprocess.run(cmd,capture_output=True,text=True)
assert failure.returncode!=0 and 'expects different type' in failure.stderr
(a.out/'invalid.diagnostic.txt').write_text(failure.stderr)
source=HERE.parent/'course/offset_cases.mlir';(a.out/'input.mlir').write_bytes(source.read_bytes())
cmd=[str(a.triton_opt),str(a.out/'input.mlir'),'--triton-combine','--canonicalize','--verify-each','--mlir-disable-threading','--mlir-print-ir-before-all','--mlir-print-ir-after-all']
passed=subprocess.run(cmd,check=True,capture_output=True,text=True)
(a.out/'output.mlir').write_text(passed.stdout);(a.out/'passes.txt').write_text(passed.stderr)
counts={}
for name,count in [('positive',1),('negative',1),('overflow',2),('different_types',2)]:
 body=re.search(r'tt.func @'+name+r'\b.*?\n  }',passed.stdout,re.S)[0]
 counts[name]=body.count('tt.addptr');assert counts[name]==count
assert 'IR Dump Before' in passed.stderr and 'IR Dump After' in passed.stderr
report={'type_error_exit':failure.returncode,'successful_command':cmd,'pass_trace':'passes.txt','operation_counts':counts,'device_execution':False}
(a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Type error located; Pass trace captured; addptr counts:',counts)
