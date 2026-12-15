"""Record actual NVIDIA PassManagers and checkpoint a TTIR-to-PTX compilation."""
import argparse
import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
COMMIT='c01b6774b1865984607d89d89d3a10833de92037'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE/'transpose.mlir')
    p.add_argument('--output',type=Path,default=HERE.parent/'runs/pipelines')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    import triton
    from triton._C.libtriton import ir,nvidia,passes
    from triton.backends.compiler import GPUTarget,Language
    import triton.backends.nvidia.compiler as nv
    if triton.__version__!='3.8.0':raise RuntimeError('Use Triton 3.8.0')
    ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
    def parse(path):
        mod=ir.parse_mlir_module(str(path.resolve()),ctx);mod.context=ctx;return mod
    def save(name,module):(out/name).write_text((module.str_nodebug() if hasattr(module,'str_nodebug') else str(module))+'\n')
    module=parse(args.input);save('input.mlir',module)
    backend=nv.CUDABackend(GPUTarget('cuda',89,32))
    opt=backend.parse_options({'num_warps':4,'num_stages':1})
    stage_table={};backend.add_stages(stage_table,opt,Language.TRITON)
    # Return the original native manager. Only retain a reference so the exact
    # pipeline string can be read after the real backend function executes.
    managers=[]
    class IRProxy:
        def __getattr__(self,key):return getattr(ir,key)
        def pass_manager(self,context):
            pm=ir.pass_manager(context);managers.append(pm);return pm
    original=nv.ir;nv.ir=IRProxy();metadata={};pipelines={}
    try:
        for stage in ['ttir','ttgir','llir']:
            managers.clear();module=stage_table[stage](module,metadata)
            pipelines[stage]=[pm.get_pipeline_str() for pm in managers]
            save({'ttir':'optimized_ttir.mlir','ttgir':'final_ttgir.mlir','llir':'kernel.llir.txt'}[stage],module)
        ptx=stage_table['ptx'](module,metadata);save('kernel.ptx.txt',ptx)
        cubin=stage_table['cubin'](ptx,metadata)
    finally:
        nv.ir=original
    # Re-run only the beginning of make_ttgir to expose phase-internal IR.
    m=parse(out/'optimized_ttir.mlir');prefix=[]
    steps=[('p0_initial.mlir',lambda pm:passes.ttir.add_convert_to_ttgpuir(pm,'cuda:89',4,32,1)),
           ('p1_coalesce.mlir',passes.ttgpuir.add_coalesce),
           ('p2_pre_cleanup.mlir',lambda pm:(passes.ttgpuir.add_f32_dot_tc(pm,True),nvidia.passes.ttnvgpuir.add_plan_cta(pm))),
           ('p3_cleanup.mlir',passes.ttgpuir.add_remove_layout_conversions)]
    for filename,register in steps:
        pm=ir.pass_manager(ctx);register(pm);pm.run(m,filename);save(filename,m)
        prefix.append({'file':filename,'passes':pm.get_pipeline_str(),'convert_layouts':len(re.findall(r'= ttg.convert_layout ',str(m)))})
    manager_file={stage:'\n'.join(values) for stage,values in pipelines.items()}
    for stage,txt in manager_file.items():save(stage+'_passes.txt',txt)
    report={'commit':COMMIT,'triton':triton.__version__,'target':'sm_89','options':{'num_warps':4,'num_stages':1},
            'stage_keys':list(stage_table),'prefix':prefix,'pass_managers':pipelines,
            'final_conversions':len(re.findall(r'= ttg.convert_layout ',(out/'final_ttgir.mlir').read_text())),
            'shared_bytes':metadata['shared'],'cubin_sha256':hashlib.sha256(cubin).hexdigest(),
            'input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
            'observer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'device_execution':False,'scope':'Actual backend functions and native PassManagers; prefix checkpoints separately replayed'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Stages:',report['stage_keys']);print('Checkpoints:',prefix);print('Final:',report['final_conversions'],'conversions;',report['shared_bytes'],'shared bytes')


if __name__=='__main__':main()
