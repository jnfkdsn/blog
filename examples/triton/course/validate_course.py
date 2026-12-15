"""Native single-pass observations and structural checks; no device execution."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ir',action='store_true',required=True)
    p.add_argument('--triton-opt',type=Path,default=ROOT/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    p.add_argument('--output',type=Path,default=HERE.parent/'runs/course/native')
    a=p.parse_args();results=[];commands=[];out=a.output;out.mkdir(parents=True,exist_ok=True)
    for name,op,expected in [('offset_cases','tt.addptr',{'positive':1,'negative':1,'overflow':2,'different_types':2}),('ttir_memory','arith.select',{'same_mask':0,'different_mask':1})]:
        src=HERE/f'{name}.mlir';cmd=[str(a.triton_opt.resolve()),str(src),'--triton-combine','--canonicalize','--verify-each'];commands.append(cmd);r=subprocess.run(cmd,text=True,capture_output=True,check=True)
        (out/f'{name}.mlir').write_text(r.stdout)
        print('INPUT:',src.read_text(),'OUTPUT:',r.stdout)
        bodies=re.split(r'tt.func\s+(?:public\s+)?@',r.stdout)[1:]
        actual={b.split('(')[0]:b.count(op) for b in bodies}
        assert actual==expected,(name,actual,expected)
        if name=='offset_cases':
            for body in bodies:
                fn=body.split('(')[0];base=re.search(r'\((%[\w.-]+):',body)[1]
                increments=re.findall(r'(%[\w.-]+) = tt.addptr (%[\w.-]+), (%[\w.-]+) :',body)
                assert increments[0][1]==base
                for prev,following in zip(increments,increments[1:]):assert following[1]==prev[0]
                assert re.search(r'tt.return (%[\w.-]+)',body)[1]==increments[-1][0]
                constants={v:int(n) for v,n in re.findall(r'(%[\w.-]+) = arith.constant (-?\d+) : i\d+',body)}
                values=[constants[step[2]] for step in increments]
                assert values=={'positive':[25],'negative':[-7],'overflow':[2147483647,1],'different_types':[1,2]}[fn],(fn,values)
        results.append(dict(case=name,counts=actual))
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
    (out/'provenance.json').write_text(json.dumps({'tool':str(a.triton_opt.resolve()),'sha256':hashlib.sha256(a.triton_opt.read_bytes()).hexdigest(),'commands':commands,'device_execution':False},indent=2)+'\n')
if __name__=='__main__':main()
