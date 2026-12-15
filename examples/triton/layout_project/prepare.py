"""Copy the pinned clean source into a new project workspace without altering it."""
import argparse
from pathlib import Path
import shutil
import subprocess

COMMIT='c01b6774b1865984607d89d89d3a10833de92037'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',required=True,type=Path)
p.add_argument('--destination',required=True,type=Path)
a=p.parse_args();src=a.source.resolve();dst=a.destination.resolve()
if dst.exists() or src==dst or src in dst.parents:p.error('Use a new destination outside the source; existing work is preserved.')
if subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()!=COMMIT:p.error('Unexpected source commit.')
if subprocess.check_output(['git','-C',str(src),'status','--porcelain'],text=True).strip():p.error('Baseline source must be clean.')
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('.git','build','__pycache__','.cache','*.egg-info'))
(dst/'COURSE_TASK.txt').write_text(f'Layout project, baseline {COMMIT}\nRecord your hypothesis before editing CoalesceUtils.cpp. No decision has been supplied.\n')
print('Source:',dst)
