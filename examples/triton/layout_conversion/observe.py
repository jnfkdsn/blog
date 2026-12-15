"""Observe native layout conversion, LLVM lowering and offline sm_89 PTX.

Run from blog with the pinned Triton 3.8.0 environment. No GPU is accessed.
Edit a supplied .mlir file and pass --input to observe your own variant.
"""
import argparse
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[3]
COMMIT='c01b6774b1865984607d89d89d3a10833de92037'


def inspect_input(text):
    layouts={}
    for name in ['src','dst']:
        body=re.search(r'#'+name+r' = #ttg.blocked<\{([^}]+)\}>',text)[1]
        layouts[name]=[ast.literal_eval(re.search(key+r'\s*=\s*(\[[^]]+\])',body)[1])
                       for key in ['sizePerThread','threadsPerWarp','warpsPerCTA','order']]
    dims=re.search(r'ttg.convert_layout.*tensor<(\d+)x(\d+)xf32, #src>',text)
    shape=list(map(int,dims.groups()))
    warps=re.search(r'"ttg.num-warps"\s*=\s*(\d+)\s*:',text)
    assert warps, 'Expected explicit module warp count'
    return shape,layouts,int(warps[1])


def observe(source,output,tool):
    import triton
    from triton._C import libtriton
    from triton._C.libtriton import gluon_ir,ir
    from triton.experimental.gluon.language import BlockedLayout
    from triton.tools import LinearLayout
    from triton.backends.compiler import GPUTarget
    if triton.__version__!='3.8.0': raise RuntimeError('Use the pinned Triton 3.8.0 environment')
    source=source.resolve();output=output.resolve()
    if source==output/'input.mlir': raise ValueError('Use another output directory to preserve input')
    output.mkdir(parents=True,exist_ok=True)
    text=source.read_text();shape,layouts,warps=inspect_input(text)
    (output/'input.mlir').write_text(text)
    ctx=ir.context();ir.load_dialects(ctx);builder=gluon_ir.GluonOpBuilder(ctx)
    native={}
    for name,args in layouts.items():
        ll=builder.to_linear_layout(BlockedLayout(*args)._to_ir(builder),shape)
        bases=list(zip(['register','lane','warp','block'],[ll.reg_bases,ll.lane_bases,ll.warp_bases,ll.block_bases]))
        native[name]=LinearLayout.from_bases(bases,['dim0','dim1'],shape)
    conversion=native['dst'].invert_and_compose(native['src'])
    mapping=[]
    bases=dict(native['dst'].bases)
    dims=list(bases)
    changed={dim:0 for dim in dims}
    for values in itertools.product(*(range(1<<len(bases[d])) for d in dims)):
        dst=dict(zip(dims,values));src=conversion.apply(dst);logical=native['dst'].apply(dst)
        assert native['src'].apply(src)==logical
        mapping.append({'destination':dst,'logical':logical,'source':src})
        for dim in dims:changed[dim]+=dst[dim]!=src[dim]
    (output/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
    lines=['destination (warp,lane,slot) -> logical (i,j) -> source (warp,lane,slot)']
    for row in sorted(mapping,key=lambda r:tuple(r['destination'][k] for k in ['warp','lane','register'])):
        pos=lambda key:tuple(row[key][k] for k in ['warp','lane','register'])
        lines.append(f"{pos('destination')} -> {tuple(row['logical'].values())} -> {pos('source')}")
    (output/'mapping.txt').write_text('\n'.join(lines)+'\n')
    (output/'layouts.txt').write_text('Source\n'+str(native['src'])+'\nDestination\n'+str(native['dst'])+'\nDestination -> source\n'+str(conversion))
    commands=[]
    def run(path,name,*passes):
        command=[str(tool),str(path),*passes,'--verify-each']
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        commands.append(command)
        (output/name).write_text(result.stdout)
        if result.stderr:(output/(name+'.diagnostics.txt')).write_text(result.stderr)
    alloc='--allocate-shared-memory-nv=compute-capability=89 ptx-version=88'
    lower='--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88'
    run(output/'input.mlir','allocated.mlir',alloc)
    run(output/'allocated.mlir','lowered.mlir',lower,'--reconcile-unrealized-casts')

    # A small device function isolates the conversion's aggregate lowering from
    # index construction. Its input/output values stay live through tt.return.
    aliases='\n'.join(line for line in text.splitlines() if line.startswith('#'))
    attrs=re.search(r'module attributes (\{[^\n]+\}) \{',text)[1]
    ty='x'.join(map(str,shape))+'xf32'
    conv=aliases+f'''\nmodule attributes {attrs} {{
 tt.func private @convert(%v: tensor<{ty}, #src>) -> tensor<{ty}, #dst> {{
  %r = ttg.convert_layout %v : tensor<{ty}, #src> -> tensor<{ty}, #dst>
  tt.return %r : tensor<{ty}, #dst>
 }}
}}
'''
    (output/'conversion_only.mlir').write_text(conv)
    run(output/'conversion_only.mlir','conversion_lowered.mlir',alloc,lower,'--reconcile-unrealized-casts')

    cache=output/'.cache';cache.mkdir(exist_ok=True)
    os.environ['TRITON_CACHE_DIR']=str(cache)
    ttgir=cache/'input.ttgir';ttgir.write_text(text)
    kernel=triton.compile(str(ttgir),target=GPUTarget('cuda',89,32),options={'num_warps':warps,'num_stages':1})
    for key in ['llir','ptx']:(output/f'kernel.{key}.txt').write_text(kernel.asm[key])
    tokens=['ld.global','st.global','shfl.','st.shared','ld.shared','bar.sync','bar.warp','selp.']
    instructions=[line.strip() for line in kernel.asm['ptx'].splitlines() if any(t in line for t in tokens)]
    counts={t:sum(t in line for line in instructions) for t in tokens}
    report={'reference_source_commit':COMMIT,'triton':triton.__version__,
            'command':[sys.executable,*sys.argv],'native_commands':commands,
            'input_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'observer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'triton_opt_sha256':hashlib.sha256(tool.read_bytes()).hexdigest(),
            'libtriton_sha256':hashlib.sha256(Path(libtriton.__file__).read_bytes()).hexdigest(),
            'shape':shape,'layouts':layouts,'num_warps':warps,'target':'sm_89',
            'verified_mapping_positions':len(mapping),'changed_coordinates':changed,
            'shared_bytes':kernel.metadata.shared,'instruction_counts':counts,
            'selected_ptx':instructions,'device_execution':False,
            'compilation_scope':'Enter LLVM/toolchain stages directly from fixed TTGIR; no TTGIR optimization pipeline rerun.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    summary=f'{source.name}: shape={shape}, shared={kernel.metadata.shared} bytes\nChanged coordinates: {changed}\n'+ '\n'.join(instructions)+'\n'
    (output/'summary.txt').write_text(summary)
    print(summary)
    print(f'Saved native maps, input/allocated/lowered IR and LLVM/PTX in {output}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',nargs='*',metavar='CASE',help='thread, warp, shared, warp_shared; defaults to all four')
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path,default=HERE.parent/'runs/layout_conversion')
    p.add_argument('--triton-opt',type=Path,default=WORKSPACE/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    args=p.parse_args()
    if set(args.cases)-{'thread','warp','shared','warp_shared'}:p.error('Unknown case name')
    if args.input:
        if args.cases:p.error('Use --input or named cases')
        observe(args.input,args.output,args.triton_opt.resolve())
    else:
        for case in args.cases or ['thread','warp','shared','warp_shared']:
            observe(HERE/(case+'.mlir'),args.output/case,args.triton_opt.resolve())


if __name__=='__main__':main()
