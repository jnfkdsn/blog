"""Prepare an isolated native C++ lane-mask exercise; preserve all existing work."""
import argparse,shutil,subprocess
from pathlib import Path
COMMIT='c01b6774b1865984607d89d89d3a10833de92037'
REL='lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp'
OLD='''      if (laneBases[bit][op.getAxis()] != 0) {
        reduceLaneIdMask |= 1u << bit;
      }'''
NEW='''      // TODO T3: include this lane bit only when it changes the reduction
      // coordinate. Preserve bits that belong to different output elements.
      reduceLaneIdMask |= 1u << bit;'''
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
 src,dst=a.source.resolve(),a.destination.resolve()
 if dst.exists() or src==dst or src in dst.parents:p.error('Use a new directory outside the baseline checkout')
 if subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()!=COMMIT or subprocess.check_output(['git','-C',str(src),'status','--porcelain'],text=True).strip():p.error('Expected clean pinned source')
 code=(src/REL).read_text()
 if code.count(OLD)!=1:p.error('Expected one lane-mask decision')
 shutil.copytree(src,dst,ignore=shutil.ignore_patterns('.git','build','__pycache__','.cache','*.egg-info'))
 (dst/REL).write_text(code.replace(OLD,NEW));(dst/'COURSE_TASK.txt').write_text('T3: choose lane bits from the reduction axis in '+REL+'\nSource: '+COMMIT+'\n')
 print(dst/REL)
if __name__=='__main__':main()
