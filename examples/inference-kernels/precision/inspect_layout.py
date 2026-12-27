"""Read compiler products from DUMP_LAYOUT. Only the operations used in the text are copied."""
from pathlib import Path
import subprocess
import sys


def capture(directory):
    text=[]
    for fmt in ['group','mx8','mx4']:
        path=directory/fmt
        ptx=path.with_suffix('.ptx').read_text().splitlines()
        sass=subprocess.check_output(['cuobjdump','-sass',str(path.with_suffix('.cubin'))],text=True)
        p=[s.strip() for s in ptx if s.strip().startswith('mma.sync')]
        q=[s.strip().split(';')[0].strip() for s in sass.splitlines() if 'MMA.' in s]
        text += [fmt,f'PTX static occurrences {len(p)}',*p[:1],
                 f'SASS static occurrences {len(q)}',*q[:1],'']
    (directory/'instructions.txt').write_text('\n'.join(text))
    text=[]
    for path in ['plain','fused','join']:
        lines=(directory/(path+'.ttgir')).read_text().splitlines()
        text += [path,*[s.strip().split(' loc(')[0] for s in lines if s.startswith('#blocked')
                        or '}) : (tensor<32x128xf32' in s],'']
    (directory/'layouts.txt').write_text('\n'.join(text))


if __name__=='__main__':
    capture(Path(sys.argv[1]))
