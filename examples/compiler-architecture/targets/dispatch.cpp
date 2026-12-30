// One CUDA runtime stream is also a Driver API stream. No custom allocator or graphs.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

template<int R> struct View {
  float *base, *data;
  int64_t offset, sizes[R], strides[R];
};
extern "C" void _mlir_ciface_post(View<2>*,View<1>*,View<2>*);

static void ok(int code, int line) {
  if (code) {
    std::fprintf(stderr,"error at line %d, status %d\n",line,code);
    std::exit(2);
  }
}
#define CHECK(call) ok((call), __LINE__)

int main() {
  constexpr int M=2, K=3, N=5;
  cudaDeviceProp prop;
  CHECK(cudaSetDevice(0));
  CHECK(cudaGetDeviceProperties(&prop,0));
  std::printf("%s sm_%d%d\n",prop.name,prop.major,prop.minor);
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  cublasHandle_t blas;
  CHECK(cublasCreate(&blas));
  CHECK(cublasSetStream(blas,stream));
  CUmodule mod;
  CUfunction post;
  CHECK(cuModuleLoad(&mod,"post.ptx"));
  CHECK(cuModuleGetFunction(&post,mod,"post_kernel"));

  float x[M*K], w[K*N], b[N], c[M*N], cpu[M*N], product[M*N], y[M*N];
  float *dx, *dw, *db, *dc, *dy;
  CHECK(cudaMalloc((void**)&dx,sizeof x));
  CHECK(cudaMalloc((void**)&dw,sizeof w));
  CHECK(cudaMalloc((void**)&db,sizeof b));
  CHECK(cudaMalloc((void**)&dc,sizeof c));
  CHECK(cudaMalloc((void**)&dy,sizeof y));
  View<2> a{c,c,0,{M,N},{N,1}}, out{cpu,cpu,0,{M,N},{N,1}};
  View<1> bias{b,b,0,{N},{1}};
  cudaEvent_t visible;
  CHECK(cudaEventCreateWithFlags(&visible,cudaEventDisableTiming));
  void *args[]={&dc,&db,&dy};
  float one=1, zero=0;
  int version;
  CHECK(cublasGetVersion(blas,&version));
  std::printf("cuBLAS %d GemmEx N,N (%d,%d,%d) ld=(%d,%d,%d) W before X\n",
              version,N,M,K,N,K,N);
  for (int t=0;t<17;++t) {
    for (int i=0;i<M*K;++i) x[i]=float((i*3+t)%11-4);
    for (int j=0;j<K*N;++j) w[j]=float((j*5+2*t)%13-6);
    for (int j=0;j<N;++j) b[j]=float(j-t%5);
    for (int i=0;i<M;++i)
      for (int j=0;j<N;++j) {
        float sum=0;
        for (int p=0;p<K;++p) sum+=x[i*K+p]*w[p*N+j];
        c[i*N+j]=sum;
        cpu[i*N+j]=-99;
      }
    _mlir_ciface_post(&a,&bias,&out);
    CHECK(cudaMemcpyAsync(dx,x,sizeof x,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(dw,w,sizeof w,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(db,b,sizeof b,cudaMemcpyHostToDevice,stream));
    CHECK(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,
          &one,dw,CUDA_R_32F,N,dx,CUDA_R_32F,K,&zero,dc,CUDA_R_32F,N,
          CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
    CHECK(cudaMemsetAsync(dy,0xff,sizeof y,stream));
    CHECK(cuLaunchKernel(post,M,1,1,8,1,1,0,stream,args,nullptr));
    CHECK(cudaMemcpyAsync(y,dy,sizeof y,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(product,dc,sizeof c,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaEventRecord(visible,stream));
    CHECK(cudaEventSynchronize(visible));
    if (!t) {
      for (int i=0;i<M;++i) {
        std::printf("row %d  C",i);
        for (int j=0;j<N;++j) std::printf(" %.0f",product[i*N+j]);
        std::printf("  Y");
        for (int j=0;j<N;++j) std::printf(" %.0f",y[i*N+j]);
        std::puts("");
      }
    }
    for (int i=0;i<M*N;++i)
      if (c[i]!=product[i] || y[i]!=cpu[i] || y[i]!=std::max(0.f,c[i]+b[i%N])) {
        std::fprintf(stderr,"trial %d mismatch at %d\n",t,i);
        return 1;
      }
  }
  std::puts("17 x (GemmEx, post_kernel 2x8, C and Y downloads, completion event)");
  std::puts("170 products and 170 outputs agree with CPU, _mlir_ciface_post called 17 times");
  CHECK(cudaEventDestroy(visible));
  CHECK(cudaFree(dx)); CHECK(cudaFree(dw)); CHECK(cudaFree(db));
  CHECK(cudaFree(dc)); CHECK(cudaFree(dy));
  CHECK(cuModuleUnload(mod));
  CHECK(cublasDestroy(blas));
  CHECK(cudaStreamDestroy(stream));
}
