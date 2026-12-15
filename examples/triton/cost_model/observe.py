"""Compare explicit traffic/resource models with existing measured GEMM data."""
import argparse,json,importlib.util,math
from pathlib import Path
import triton
from triton.runtime.autotuner import Autotuner
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('gemm_example',HERE.parent/'gemm_pipeline/observe.py');gemm=importlib.util.module_from_spec(spec);spec.loader.exec_module(gemm)


def traffic(M,N,K,BM,BN):
    gm,gn=triton.cdiv(M,BM),triton.cdiv(N,BN)
    return 2*(gn*M*K+gm*K*N)+4*M*N


def early_prune(configs,named_args,**kwargs):
    # The real kernel's range dimensions must be powers of two.
    return [c for c in configs if all(v>0 and (v&(v-1))==0 for v in [c.kwargs['BM'],c.kwargs['BN']])]


def estimate_us(M,N,K,BM,BN,**kwargs):
    # Illustrative common effective rate: 500 GB/s, not a queried hardware peak.
    return traffic(M,N,K,BM,BN)/500_000


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--top-k',type=int,default=2);ap.add_argument('--out',type=Path,default=HERE.parent/'results/cost_model');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    measured=json.loads((HERE.parent/'results/gemm_pipeline/report.json').read_text());M,N,K=measured['bench']['shape'];rows={}
    configs=[];names={}
    for name in measured['bench']['cases']:
        bm,bn,stages,limit,epilogue=gemm.CONFIGS[name]
        config=triton.Config({'BM':bm,'BN':bn,'EPILOGUE':epilogue},num_warps=4,num_stages=stages,maxnreg=limit)
        configs.append(config);names[config]=name
        actual=measured['bench']['cases'][name]
        flops=2*M*N*K;minimum=2*(M*K+K*N)+4*M*N;logical=traffic(M,N,K,bm,bn)
        smem=actual['shared_bytes_per_cta'];regs=actual['registers_per_thread'];limits=actual['device_limits']
        ideal_bounds={'threads':limits['max_threads_per_sm']//128,'registers':limits['registers_per_sm']//(regs*128),'shared':limits['shared_bytes_per_sm']//smem}
        rows[name]={'BM':bm,'BN':bn,'stages':stages,'grid_ctas':math.ceil(M/bm)*math.ceil(N/bn),'useful_io_bytes':minimum,'tile_logical_bytes':logical,'flops':flops,'useful_io_intensity':flops/minimum,'tile_logical_intensity':flops/logical,'estimated_us':estimate_us(M,N,K,bm,bn),'ideal_cta_bounds':ideal_bounds,'driver_cta_bound':actual['max_active_ctas_per_sm'],'registers':regs,'shared_bytes':smem,'local_bytes_per_thread':actual['local_bytes_per_thread'],'measured_median_us':1000*actual['median_ms'],'useful_io_GBs':minimum/(actual['median_ms']*1e6),'tflops':actual['tflops']}
    invalid=triton.Config({'BM':48,'BN':64,'EPILOGUE':False},num_warps=4,num_stages=3);configs.append(invalid);names[invalid]='invalid_BM48'
    tuner=Autotuner(gemm.matmul,gemm.matmul.arg_names,configs,key=['M','N','K'],reset_to_zero=None,restore_value=None,prune_configs_by={'early_config_prune':early_prune,'perf_model':estimate_us,'top_k':args.top_k})
    tuner.nargs={'M':M,'N':N,'K':K}
    selected=tuner.prune_configs({})
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','shape':[M,N,K],'measurement_source':'../gemm_pipeline/report.json; existing six-round GPU measurements, not rerun','model_rate_GBs':500,'top_k':args.top_k,'candidates':[names[c] for c in configs],'after_early_prune':[names[c] for c in early_prune(configs,tuner.nargs)],'after_perf_prune':[names[c] for c in selected],'rows':rows}
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
