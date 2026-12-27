// One page of K in NHD. Extract head 3, then store the packed rows for a bitwise check.
// CUDA Toolkit 12.4. Do not launch the SM90 function with an uninitialized tensor map.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cassert>
#include <cstdio>
using U = unsigned short;
constexpr int H=8, D=128, S=16, HEAD=3;

extern "C" __global__ void read_head(const U* k, U* out,
                                     const __grid_constant__ CUtensorMap desc) {
  __shared__ __align__(128) U tile[S][D];
  int t=threadIdx.x;
#if __CUDA_ARCH__ >= 900
  namespace ex = cuda::device::experimental;
  __shared__ cuda::barrier<cuda::thread_scope_block> done;
  if (t==0) {
    init(&done,blockDim.x);
    ex::fence_proxy_async_shared_cta();
  }
  __syncthreads();
  if (t==0) {
    ex::cp_async_bulk_tensor_2d_global_to_shared(tile,&desc,0,0,done);
    auto token=cuda::device::barrier_arrive_tx(done,1,sizeof(tile));
    done.wait(std::move(token));
  } else {
    done.arrive_and_wait();
  }
#else
  #pragma unroll
  for(int j=0; j<2; ++j){
    int row=t/16+j*8;
    int col=(t%16)*8;
    unsigned addr=__cvta_generic_to_shared(&tile[row][col]);
    const U* src=k+(row*H+HEAD)*D+col;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;":::"memory");
  __syncthreads();
#endif
  // Column t can be supplied by a different warp from the one consuming it.
  for (int row=0;row<S;++row) out[row*D+t]=tile[row][t];
}

#ifndef DEVICE_ONLY
#define CUDA(x) do { auto status=(x); if(status!=cudaSuccess) { \
  std::fprintf(stderr,"%s\n",cudaGetErrorString(status)); return 1; } }while(0)
int main(){
  U *k,*out;
  U x[S*H*D],y[S*D];
  for(int i=0;i<S*H*D;i++) x[i]=i;
  CUDA(cudaMalloc(&k,sizeof(x)));
  CUDA(cudaMalloc(&out,sizeof(y)));
  CUDA(cudaMemcpy(k,x,sizeof(x),cudaMemcpyHostToDevice));
  cudaDeviceProp prop{};
  CUDA(cudaGetDeviceProperties(&prop,0));
  CUtensorMap map{};
  if (prop.major>=9) {
    cuuint64_t dims[]={D,S}, stride[]={H*D*sizeof(U)};
    cuuint32_t box[]={D,S}, step[]={1,1};
    CUresult ok=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT16,2,k+HEAD*D,
      dims,stride,box,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (ok!=CUDA_SUCCESS) return 2;
  }
  read_head<<<1,D>>>(k,out,map);
  CUDA(cudaGetLastError());
  CUDA(cudaMemcpy(y,out,sizeof(y),cudaMemcpyDeviceToHost));
  for(int i=0;i<S*D;i++) if(y[i]!=x[((i/D)*H+HEAD)*D+i%D]) return 3;
  std::printf("%s: matched %d uint16 words\n",prop.name,S*D);
  CUDA(cudaFree(k)); CUDA(cudaFree(out));
}
#endif
