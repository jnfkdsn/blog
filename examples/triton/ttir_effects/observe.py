"""Run native CSE and masked-select Combine with observable effects."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--triton-opt',type=Path,default=HERE.parents[3]/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt');p.add_argument('--output',type=Path,default=HERE.parent/'runs/ttir_effects');p.add_argument('--input',type=Path);p.add_argument('--pass-name',choices=['cse','triton-combine'],default='triton-combine')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cases=[(args.input,args.pass_name)] if args.input else [(HERE/'load_cse.mlir','cse'),(HERE/'masked_select.mlir','triton-combine')]
    rows=[]
    for path,pass_name in cases:
        folder=args.output/path.stem;folder.mkdir(exist_ok=True)
        for stage,passes in [('before',[]),('after',['--'+pass_name])]:
            cmd=[str(args.triton_opt.resolve()),str(path.resolve()),*passes,'--verify-each']
            res=subprocess.run(cmd,capture_output=True,text=True,check=True)
            (folder/f'{stage}.mlir').write_text(res.stdout)
        functions={}
        for stage in ['before','after']:
            text=(folder/f'{stage}.mlir').read_text()
            functions[stage]={}
            for name,body in re.findall(r'tt.func @(\w+)\(.*?\{\n(.*?)\n  }',text,re.S):
                functions[stage][name]={'loads':body.count('tt.load '),'stores':body.count('tt.store '),'selects':body.count('arith.select ')}
        rows.append({'case':path.stem,'pass':pass_name,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'functions':functions})
    report={'commit':'c01b6774b1865984607d89d89d3a10833de92037','binary_sha256':hashlib.sha256(args.triton_opt.read_bytes()).hexdigest(),'cases':rows,'device_execution':False}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
