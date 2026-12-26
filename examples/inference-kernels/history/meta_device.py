"""Build the two pinned *planners* in isolation. No native FlashMLA attention kernel."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from plan import dense, sparse

PRE = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <cstdlib>
namespace ku {
template<class T> __device__ T ceil_div(T n, T b) {return (n+b-1)/b;}
__device__ int ceil(int n, int b) {return b*ceil_div(n,b);}
}
namespace cutlass {using ku::ceil_div;}
namespace cute {__device__ bool elect_one_sync(){return threadIdx.x==0;}}
#define FLASH_DEVICE_ASSERT assert
#define KU_TRAP_ONLY_DEVICE_ASSERT assert
#define OK(x) do{auto e=(x);if(e!=cudaSuccess){puts(cudaGetErrorString(e));exit(1);}}while(0)
struct alignas(32) DecodingSchedMeta {
 int begin_req_idx, end_req_idx, begin_block_idx, end_block_idx, begin_split_idx;
 int is_first_req_splitted, is_last_req_splitted, pad;
};
// Superset for a standalone launch. Not ABI compatible with the host libraries.
struct GetDecodeSchedMetaParams {
 int b=3, block_size_n=64, block_size_topk=64, fixed_overhead_num_blocks=5;
 int num_sm_parts=4, topk=-1, extra_topk=0;
 int *topk_length=nullptr, *extra_topk_length=nullptr, *seqlens_k_ptr=nullptr;
 int *num_splits_ptr=nullptr;
 DecodingSchedMeta *tile_scheduler_metadata_ptr=nullptr;
};
"""
POST = r"""
int main(){
 GetDecodeSchedMetaParams p;
 int init[] = {129,961,193, 65,64, 63,0};
 int *lens=nullptr;
 OK(cudaMalloc(&lens,sizeof(init)));
 OK(cudaMemcpy(lens,init,sizeof(init),cudaMemcpyHostToDevice));
 OK(cudaMalloc(&p.tile_scheduler_metadata_ptr,16*sizeof(DecodingSchedMeta)));
 OK(cudaMalloc(&p.num_splits_ptr,4*sizeof(int)));
 p.seqlens_k_ptr=lens;
 for(int mode=0;mode<2;mode++){
   if(mode==0){
     full::get_mla_metadata_kernel<<<1,32,16*sizeof(int)>>>(p);
   }else{
     p.b=2; p.num_sm_parts=16; p.topk=128; p.extra_topk=576;
     p.topk_length=lens+3; p.extra_topk_length=lens+5;
     selected::get_mla_metadata_kernel<true,true,true><<<1,32,9*sizeof(int)>>>(p);
   }
   OK(cudaDeviceSynchronize());
   DecodingSchedMeta m[4];
   int ptr[4];
   OK(cudaMemcpy(m,p.tile_scheduler_metadata_ptr,sizeof(m),cudaMemcpyDeviceToHost));
   OK(cudaMemcpy(ptr,p.num_splits_ptr,(p.b+1)*sizeof(int),cudaMemcpyDeviceToHost));
   for(auto a:m) printf("%d %d %d %d %d %d %d\n",a.begin_req_idx,a.end_req_idx,
     a.begin_block_idx,a.end_block_idx,a.begin_split_idx,a.is_first_req_splitted,a.is_last_req_splitted);
   for(int j=0;j<=p.b;j++)printf("%d ",ptr[j]);
   puts("");
 }
 OK(cudaFree(p.tile_scheduler_metadata_ptr));OK(cudaFree(p.num_splits_ptr));OK(cudaFree(lens));
}
"""


def body(path, digest):
    s = path.read_text().split('namespace smxx::decode {')[1]
    s = s.split('void run_get_decoding_sched_meta_kernel')[0].strip()
    if sha256(s.encode()).hexdigest() != digest:
        raise ValueError(f'expected pinned scheduler at {path}')
    # SM89 has no thread block clusters. Launch a single 32-thread block.
    return s.replace("__launch_bounds__(32, 1, 1)", "__launch_bounds__(32, 1)")


def expected(plan):
    _, tasks, ptr = plan
    for work in tasks:
        if not work:
            continue
        r, a, _, n = work[0]
        t, _, b, _ = work[-1]
        yield [r, t, a, b, n, int(ptr[r+1]-ptr[r]>1), int(ptr[t+1]-ptr[t]>1)]
    yield ptr


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dense_source', type=Path)
    ap.add_argument('sparse_source', type=Path)
    opt = ap.parse_args()
    d = body(opt.dense_source, '4e452348bb60b96e9be92891af250beae257a394da7b53ea2905cd7e48dff9f8')
    s = body(opt.sparse_source, 'f3e4e85a6838b0f91750ac4ee6a37f68f0836c979c7d7298973f1bde648b5f4a')
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp)/'check.cu', Path(tmp)/'check'
        src.write_text(PRE+'\nnamespace full {\n'+d+'\n}\nnamespace selected {\n'+s+'\n}\n'+POST)
        subprocess.run(['nvcc', '-std=c++17', '-arch=native', str(src), '-o', str(exe)], check=True)
        record = subprocess.check_output([exe], text=True)
    actual = [list(map(int, line.split())) for line in record.splitlines()]
    assert actual[:5] == list(expected(dense([129,961,193], 8)))
    assert actual[5:] == list(expected(sparse([65,64],[63,0],(128,576),16,64)))
    print(record, end='')
    print('both isolated metadata kernels agree with plan.py')
