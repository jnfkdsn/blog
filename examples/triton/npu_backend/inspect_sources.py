"""Inspect pinned NPU sources and test contracts; does not run NPU passes."""
import argparse,ast,hashlib,itertools,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]

def main():
    p=argparse.ArgumentParser();p.add_argument('--triton-ascend',type=Path,default=ROOT/'upstream/triton-ascend');p.add_argument('--npu-ir',type=Path,default=ROOT/'upstream/AscendNPU-IR');p.add_argument('--out',type=Path,default=HERE.parent/'results/npu_backend');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    expected=['2badfc89e70a9b7a5e88463a116c2feddce4b101','37c6ebc33d1789500014e6a7b2b62164b3cb566b']
    for folder,commit in zip([a.triton_ascend,a.npu_ir],expected):
        assert subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()==commit
    c=a.triton_ascend/'third_party/ascend/backend/compiler.py';text=c.read_text();tree=ast.parse(text)
    func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ttir_to_linalg')
    calls=sorted((n.lineno,ast.unparse(n.func)) for n in ast.walk(func) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr.startswith('add_'))
    h=(a.npu_ir/'bishengir/lib/Dialect/HFusion/Pipelines/HFusionPipelines.cpp').read_text()
    start=h.index('void buildHFusionPipelines');body=h[start:h.index('//===',start)]
    assert 'if (!options.enableTritonKernelCompile)' in body
    assert body.index('hfusionAutoSchedulePipeline') < body.index('} else {')
    tests=[(a.triton_ascend,'third_party/ascend/unittest/Conversion/General/TritonToLinalg/legal_stride.mlir','legal_stride.mlir'),(a.npu_ir,'bishengir/test/Dialect/HIVM/infer-hivm-mem-scope.mlir','infer_scope.mlir'),(a.npu_ir,'bishengir/test/Dialect/HIVM/inject-sync.mlir','inject_sync.mlir')]
    manifest=[]
    for root,relative,name in tests:
        data=(root/relative).read_bytes();(a.out/name).write_bytes(data)
        manifest.append({'file':name,'upstream':relative,'sha256':hashlib.sha256(data).hexdigest(),'kind':'upstream test input and FileCheck expectations; not locally executed'})
    # Independent address proof for the unit-dimension stride rewrite.
    addresses=[]
    for offset in [0,3,19]:
        for rows in [1,4,7]:
            old=[offset+4*i+0*j for i in range(rows) for j in range(1)]
            new=[offset+4*i+1*j for i in range(rows) for j in range(1)]
            assert old==new;addresses.append({'offset':offset,'shape':[rows,1],'addresses':old})
    old=[4*i for i in range(4) for j in range(2)];new=[4*i+j for i in range(4) for j in range(2)];assert old!=new
    # Contiguous-mask interval versus an alternating mask.
    masks=[]
    for start,n,width in itertools.product([0,8,16],[0,9,17],[8,16]):
        valid=[i for i in range(width) if start+i<n]
        length=min(width,max(0,n-start));assert valid==list(range(length))
        masks.append({'start':start,'N':n,'width':width,'valid_length':length})
    assert [i for i in range(8) if i%2==0] != list(range(4))
    report={'commits':expected,'adapter_pass_calls':[{'line':line,'call':call} for line,call in calls],'triton_hfusion_branch_skips_general_auto_schedule':True,'fixtures':manifest,'unit_dimension_address_models':addresses,'nonunit_stride_counterexample':{'old':old,'new':new},'contiguous_mask_models':masks,'native_npu_pass_execution':False,'device_execution':False}
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Source contracts:',len(calls),'pass calls;',len(addresses),'address models;',len(masks),'mask models; NPU execution: false')
if __name__=='__main__':main()
