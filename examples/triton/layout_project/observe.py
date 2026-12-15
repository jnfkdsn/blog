"""Compare one fixed TTGIR through native layout passes, then compile/execute it.

--candidate-opt uses the supplied C++ tool for Coalesce and layout cleanup.
The installed Triton consumes the resulting TTGIR at LLVM lowering; it does not
rerun the TTGIR optimizations being evaluated. GPU use is explicit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--triton-opt', type=Path, default=ROOT/'artifacts/builds/triton-3.8.0-opt/bin/triton-opt')
    p.add_argument('--candidate-opt', type=Path)
    p.add_argument('--out', type=Path, default=HERE.parent/'runs/layout_project')
    p.add_argument('--check', action='store_true')
    p.add_argument('--bench', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str((a.out/'.cache').resolve())
    import triton
    from triton.backends.compiler import GPUTarget
    assert triton.__version__ == '3.8.0'
    kernels, rows = {}, {}
    modes = [('baseline', a.triton_opt, True), ('without_coalesce', a.triton_opt, False)]
    if a.candidate_opt:
        modes.append(('candidate', a.candidate_opt, True))
    for name, tool, coalesce in modes:
        folder = a.out/name
        folder.mkdir(exist_ok=True)
        before = HERE/'input.mlir'
        commands = []
        for stage, flags in [('before', []), ('coalesced', ['--tritongpu-coalesce'] if coalesce else []),
                             ('cleaned', ['--tritongpu-remove-layout-conversions'])]:
            cmd = [str(tool.resolve()), str(before.resolve()), *flags, '--verify-each']
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            before = folder/(stage+'.mlir')
            before.write_text(result.stdout)
            commands.append(cmd)
        source = folder/'kernel.ttgir'
        source.write_bytes(before.read_bytes())
        k = triton.compile(str(source), target=GPUTarget('cuda', 89, 32), options={'num_warps': 4, 'num_stages': 1})
        kernels[name] = k
        for ext in ['llir', 'ptx']:
            (folder/('kernel.'+ext)).write_text(k.asm[ext])
        ptx = k.asm['ptx']
        rows[name] = {'tool': str(tool.resolve()), 'tool_sha256': hashlib.sha256(tool.read_bytes()).hexdigest(),
                      'commands': commands, 'remaining_conversions': source.read_text().count('ttg.convert_layout'),
                      'shared_bytes': k.metadata.shared,
                      'instructions': {token: sum(token in line for line in ptx.splitlines())
                                       for token in ['ld.global', 'st.global', 'ld.shared', 'st.shared', 'bar.sync']},
                      'global_memory_lines': [line.strip() for line in ptx.splitlines() if 'ld.global' in line or 'st.global' in line]}
    checks, timings, device = [], [], None
    if a.check or a.bench:
        import torch
        assert torch.cuda.get_device_capability() == (8, 9), 'Reference target is sm_89; retarget explicitly for another device.'
        device = {'name':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),
                  'pytorch':torch.__version__,'cuda_build':torch.version.cuda}
        for tiles in [1, 7, 4096]:
            # Positions remain exactly representable in f32. Unique values reveal transposition errors.
            x = torch.arange(tiles*1024+64, device='cuda', dtype=torch.float32)
            original = x.clone()
            for valid_cols in [0, 1, 17, 32]:
                expected = x[:tiles*1024].view(tiles,32,32).transpose(1,2).contiguous()
                expected[:,:,valid_cols:] = 0
                for name, k in kernels.items():
                    y = torch.full_like(x, -12345)
                    k[(tiles,1,1)](x,y,valid_cols)
                    torch.testing.assert_close(y[:tiles*1024].view_as(expected), expected, rtol=0, atol=0)
                    assert bool((y[tiles*1024:] == -12345).all())
                    torch.testing.assert_close(x,original,rtol=0,atol=0)
                    checks.append({'mode':name,'tiles':tiles,'valid_cols':valid_cols,'exact':True,'guard_unchanged':True})
        if a.bench:
            tiles=4096
            x=torch.randn(tiles*1024,device='cuda');y=torch.empty_like(x)
            for k in kernels.values():
                for _ in range(20): k[(tiles,1,1)](x,y,32)
            torch.cuda.synchronize()
            for round_id in range(6):
                order=list(kernels) if round_id%2==0 else list(reversed(kernels))
                for name in order:
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(30): kernels[name][(tiles,1,1)](x,y,32)
                    end.record();end.synchronize()
                    timings.append({'round':round_id,'mode':name,'ms':start.elapsed_time(end)/30})
            for name in kernels:
                ms=statistics.median(t['ms'] for t in timings if t['mode']==name)
                rows[name]['median_ms']=ms
                rows[name]['logical_GB_per_s']=2*tiles*1024*4/(ms*1e6)
        for name,k in kernels.items():
            rows[name]['registers']=k.n_regs; rows[name]['spills']=k.n_spills
    report={'triton':'3.8.0','source_commit':'c01b6774b1865984607d89d89d3a10833de92037',
            'input_sha256':hashlib.sha256((HERE/'input.mlir').read_bytes()).hexdigest(),
            'target':'sm_89','device':device,'cases':rows,'checks':checks,'timings':timings,
            'device_execution':bool(checks),'benchmark_protocol':{'tiles':4096,'valid_cols':32,'warmup':20,'rounds':6,'launches_per_round':30,'order':'alternating','working_set_note':'Repeated buffers may benefit from caches; logical bytes are not measured HBM traffic.'}}
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,row in rows.items(): print(name, row['remaining_conversions'], 'conversions;', row['shared_bytes'], 'shared bytes;',row.get('median_ms','no timing'))
    print('Exact GPU checks:',len(checks))


if __name__=='__main__':main()
