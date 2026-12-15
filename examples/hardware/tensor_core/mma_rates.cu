// nvcc -O3 -lineinfo -arch=sm_89 mma_rates.cu -o mma_rates
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

// Load two packed fragments once. Their component words are separate operands
// even when the host supplies the same numerical values in every component.
struct Operands {
  uint4 a;
  uint2 b;
};

constexpr int iterations = 512;
// Center the single chain's 2048 increments around zero.
constexpr int initial_sum = -1024;

struct FP32 {
  float v[4];
  __device__ void init(int j) {
    for (int h=0; h<4; ++h) v[h] = float(initial_sum + j);
  }
  __device__ void step(const Operands& input) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
      : "r"(input.a.x), "r"(input.a.y), "r"(input.a.z), "r"(input.a.w),
        "r"(input.b.x), "r"(input.b.y));
  }
  __device__ float get(int h) const { return v[h]; }
};

struct FP16 {
  unsigned v[2];
  __device__ void init(int j) {
    unsigned bits = __half_as_ushort(__float2half(float(initial_sum + j)));
    v[0] = v[1] = bits | (bits << 16);
  }
  __device__ void step(const Operands& input) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      : "+r"(v[0]),"+r"(v[1])
      : "r"(input.a.x), "r"(input.a.y), "r"(input.a.z), "r"(input.a.w),
        "r"(input.b.x), "r"(input.b.y));
  }
  __device__ float get(int h) const {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(v[h/2] >> (16*(h%2)))));
  }
};

template<class Acc, int chains>
__global__ void rates(float* sink, const Operands* input, int* errors) {
  const Operands fragment = *input;
  Acc d[chains];
  #pragma unroll
  for (int j=0; j<chains; ++j) d[j].init(j);
  #pragma unroll 1
  for (int k=0; k<iterations; ++k) {
    #pragma unroll
    for (int j=0; j<4; ++j) d[j%chains].step(fragment);
  }
  if (errors) {
    for (int j=0; j<chains; ++j)
      for (int h=0; h<4; ++h)
        if (d[j].get(h) != initial_sum + j + iterations*4/chains) atomicAdd(errors,1);
  }
  if (threadIdx.x % 32 == 0) {
    float sum=0;
    for (int j=0; j<chains; ++j) sum += d[j].get(0);
    sink[(blockIdx.x*blockDim.x+threadIdx.x)/32] = sum;
  }
}

void launch(int variant, int blocks, int threads, float* sink,
            const Operands* input, int* errors=nullptr) {
  switch (variant) {
    case 0: rates<FP32,1><<<blocks,threads>>>(sink,input,errors); break;
    case 1: rates<FP32,4><<<blocks,threads>>>(sink,input,errors); break;
    case 2: rates<FP16,1><<<blocks,threads>>>(sink,input,errors); break;
    case 3: rates<FP16,4><<<blocks,threads>>>(sink,input,errors); break;
  }
  check(cudaGetLastError());
}

int main() {
  cudaDeviceProp dev{};
  check(cudaGetDeviceProperties(&dev,0));
  std::printf("# %s sm_%d%d, SM count %d\n",dev.name,dev.major,dev.minor,dev.multiProcessorCount);
  int* errors;
  float* sink;
  Operands* input;
  constexpr unsigned quarter = 0x34003400u;
  const Operands host_input{{quarter, quarter, quarter, quarter}, {quarter, quarter}};
  check(cudaMalloc(&input,sizeof(Operands)));
  check(cudaMemcpy(input,&host_input,sizeof(Operands),cudaMemcpyHostToDevice));
  check(cudaMallocManaged(&errors,sizeof(int)));
  check(cudaMalloc(&sink,dev.multiProcessorCount*16*4*sizeof(float)));
  *errors=0;
  for (int v=0;v<4;++v) launch(v,2,128,sink,input,errors);
  check(cudaDeviceSynchronize());
  if (*errors) { std::fprintf(stderr,"incorrect fragment values: %d\n",*errors); return 2; }

  cudaEvent_t start,stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  std::puts("grid,blocks,threads,acc,chains,round,ms_per_launch,TFLOP_per_s");
  for (int grid=0;grid<2;++grid) {
    const int blocks=dev.multiProcessorCount*(grid ? 16 : 1);
    const int threads=grid ? 128 : 32;
    float warm_ms = 0;
    check(cudaEventRecord(start));
    while (warm_ms < 500) {
      for (int warm=0;warm<16;++warm)
        for (int v=0;v<4;++v) launch(v,blocks,threads,sink,input);
      check(cudaEventRecord(stop));
      check(cudaEventSynchronize(stop));
      check(cudaEventElapsedTime(&warm_ms,start,stop));
    }
    const int repeats=16;
    for (int r=0;r<9;++r) {
      for (int i=0;i<4;++i) {
        const int v=(r+i)%4;
        check(cudaEventRecord(start));
        for (int n=0;n<repeats;++n) launch(v,blocks,threads,sink,input);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms,start,stop));
        ms/=repeats;
        const double flops=double(blocks)*(threads/32)*iterations*4*4096;
        std::printf("%s,%d,%d,%s,%d,%d,%.7f,%.4f\n",grid?"large":"small",
          blocks,threads,v<2?"FP32":"FP16",v%2?4:1,r,ms,flops/(ms*1e9));
      }
    }
  }
  check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
  check(cudaFree(input)); check(cudaFree(sink)); check(cudaFree(errors));
}
