"""Create an isolated editable source copy for T1; never modify the baseline."""
import argparse,shutil,subprocess
from pathlib import Path
COMMIT='c01b6774b1865984607d89d89d3a10833de92037'
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--destination',required=True,type=Path);a=p.parse_args()
    src=a.source.resolve();dst=a.destination.resolve()
    if dst.exists(): p.error('destination must not exist; learner changes are never overwritten')
    if src==dst or src in dst.parents: p.error('destination must be outside baseline source')
    got=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    if got!=COMMIT:p.error('source commit differs from course baseline')
    if subprocess.check_output(['git','-C',str(src),'status','--porcelain'],text=True).strip():p.error('source checkout must be clean')
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('.git','build','__pycache__','.cache','*.egg-info'))
    path=dst/'lib/Dialect/Triton/Transforms/Combine.cpp';s=path.read_text()
    start=s.index('  if (first.getType() == second.getType()) {',s.index('bool isAddPtrOffsetCombinable'))
    end=s.index('\n}\n',start)
    s=s[:start]+'  // TODO T1: use the extracted constants and types to decide legality.\n  return false;\n'+s[end:];path.write_text(s)
    (dst/'COURSE_TASK.txt').write_text(f'T1 isolated copy from {COMMIT}\nOnly isAddPtrOffsetCombinable decision was replaced. Restore the condition and run offset_cases.mlir.\n')
    print('Edit',path);print('Build in a separate directory using guides/source_build.md.')
if __name__=='__main__':main()
