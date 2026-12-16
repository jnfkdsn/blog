// nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 access.cu -o access
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

enum class Hint { ca, cg, cs };

template<Hint hint>
__device__ __forceinline__ float read_word(const float* address) {
  float value;
  if constexpr (hint == Hint::ca)
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
  if constexpr (hint == Hint::cg)
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
  if constexpr (hint == Hint::cs)
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
  return value;
}

// The host launches exactly one warp. Only active lanes issue the load.
__global__ void map_load(const float* input, float* output, int lane_xor, int offset, int active) {
  const int lane = threadIdx.x;
  if (lane < active) output[lane] = read_word<Hint::ca>(input + (lane ^ lane_xor) + offset);
}

template<bool wide>
__global__ void four_load(const float* input, float* output) {
  const int base = 4 * threadIdx.x;
  float values[4];
  if constexpr (wide) {
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(values[0]), "=f"(values[1]), "=f"(values[2]), "=f"(values[3])
                 : "l"(input+base) : "memory");
  } else {
    #pragma unroll
    for (int i=0; i<4; ++i) values[i] = read_word<Hint::ca>(input+base+i);
  }
  #pragma unroll
  for (int i=0; i<4; ++i) output[base+i] = values[i];
}

static void probes() {
  float input[128], actual[128];
  for (int i=0; i<128; ++i) input[i] = float(i+1);
  float *src, *dst;
  check(cudaMalloc(&src,sizeof(input)));
  check(cudaMalloc(&dst,sizeof(actual)));
  check(cudaMemcpy(src,input,sizeof(input),cudaMemcpyHostToDevice));
  for (int sample=0; sample<6; ++sample) {
    const int offset = sample==2 || sample==3;
    const int active = sample==3 ? 8 : 32;
    check(cudaMemset(dst,0,sizeof(actual)));
    if (sample<4) map_load<<<1,32>>>(src,dst,sample==1,offset,active);
    else if (sample==4) four_load<false><<<1,32>>>(src,dst);
    else four_load<true><<<1,32>>>(src,dst);
    check(cudaGetLastError());
    check(cudaMemcpy(actual,dst,sizeof(actual),cudaMemcpyDeviceToHost));
    for (int i=0; i<128; ++i) {
      float expected = sample>=4 ? input[i] : 0;
      if (sample<4 && i<active) expected = input[(i ^ (sample==1))+offset];
      if (actual[i]!=expected) { std::fprintf(stderr,"probe %d slot %d failed\n",sample,i); std::exit(2); }
    }
    std::printf("probe %d: all 128 output slots match\n",sample);
  }
  check(cudaFree(src)); check(cudaFree(dst));
}

constexpr unsigned blocks = 128, threads = 128, workers = blocks * threads;
constexpr size_t stripe_bytes = workers * sizeof(float);

// Each worker reads every one of its stripe positions twice and writes one checksum.
// near: 0,0,1,1,... ; far: 0,1,...,S-1,0,1,...,S-1. S is a power of two.
template<Hint hint>
__global__ void sweep(const float* input, uint32_t* checksum, unsigned stripes, unsigned shift) {
  const unsigned tid = blockIdx.x*blockDim.x + threadIdx.x;
  uint32_t sum = 0;
  #pragma unroll 1
  for (unsigned step=0; step<2*stripes; ++step) {
    unsigned stripe = (step >> shift) & (stripes-1);
    sum += __float_as_uint(read_word<hint>(input + size_t(stripe)*workers + tid));
  }
  checksum[tid] = sum;
}

static uint32_t value_bits(uint32_t i) {
  // A mix of finite FP32 bit patterns; sums use those bits modulo 2^32.
  i ^= i >> 16; i *= 0x7feb352dU; i ^= i >> 15; i *= 0x846ca68bU; i ^= i >> 16;
  return (i & 0x807fffffU) | ((96 + ((i >> 23) & 63)) << 23);
}

// Touch a separate array before each sample, outside the timed interval.
__global__ void displace(const float* other, uint32_t* sink, unsigned stripes) {
  unsigned tid = blockIdx.x*blockDim.x + threadIdx.x;
  uint32_t sum = 0;
  for (unsigned s=0; s<stripes; ++s)
    sum += __float_as_uint(read_word<Hint::cg>(other + size_t(s)*workers + tid));
  sink[tid] = sum;
}

struct Sample {
  unsigned stripes, shift;
  Hint hint;
  float ratio;
  unsigned offset = 0;  // FP32 elements from the aligned input base
};

static const char* policy_name(Hint hint) {
  if (hint == Hint::ca) return "ca";
  return hint == Hint::cg ? "cg" : "cs";
}

static void launch(Sample s, const float* input, uint32_t* sink, cudaStream_t stream) {
  if (s.hint == Hint::ca) sweep<Hint::ca><<<blocks,threads,0,stream>>>(input,sink,s.stripes,s.shift);
  else if (s.hint == Hint::cs) sweep<Hint::cs><<<blocks,threads,0,stream>>>(input,sink,s.stripes,s.shift);
  else sweep<Hint::cg><<<blocks,threads,0,stream>>>(input,sink,s.stripes,s.shift);
  check(cudaGetLastError());
}

static void cache_experiment(bool timing, const cudaDeviceProp& prop) {
  unsigned mid = 1;
  while (2*mid*stripe_bytes <= size_t(prop.l2CacheSize)) mid *= 2;
  if (mid < 4) { std::fprintf(stderr,"test needs at least four stripes of L2\n"); std::exit(1); }
  const unsigned large = 4*mid;
  std::vector<Sample> samples;
  for (unsigned stripes : {mid/4,mid,large}) {
    samples.push_back({stripes,1,Hint::cg,0});
    samples.push_back({stripes,0,Hint::cg,0});
  }
  for (Hint hint : {Hint::ca,Hint::cs}) samples.push_back({mid/4,1,hint,0});

  const size_t budget = std::min(size_t(prop.persistingL2CacheMaxSize),mid*stripe_bytes/4);
  const size_t window = std::min(size_t(prop.accessPolicyMaxWindowSize),2*budget);
  size_t reserved = 0;
  if (budget && window) {
    check(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,budget));
    check(cudaDeviceGetLimit(&reserved,cudaLimitPersistingL2CacheSize));
    if (reserved) {
      samples.push_back({large,0,Hint::cg,0.5f});
      samples.push_back({large,0,Hint::cg,1.0f});
    }
  }
  samples.push_back({large,0,Hint::cg,0,1});
  std::fprintf(stderr,"L2=%d bytes, reserved=%zu bytes, window=%zu bytes\n",prop.l2CacheSize,reserved,window);

  float *input, *other;
  uint32_t* sink;
  const size_t count = size_t(large)*workers;
  std::vector<uint32_t> host(count+1);
  for (size_t i=0; i<host.size(); ++i) host[i]=value_bits(i);
  check(cudaMalloc(&input,host.size()*sizeof(float))); check(cudaMalloc(&other,count*sizeof(float)));
  check(cudaMalloc(&sink,workers*sizeof(uint32_t)));
  check(cudaMemcpy(input,host.data(),host.size()*sizeof(float),cudaMemcpyHostToDevice));
  check(cudaMemcpy(other,host.data(),count*sizeof(float),cudaMemcpyHostToDevice));

  std::vector<std::vector<uint32_t>> expected(3,std::vector<uint32_t>(workers));
  const unsigned sizes[] = {mid/4,mid,large};
  for (int k=0; k<3; ++k)
    for (size_t i=0; i<size_t(sizes[k])*workers; ++i) expected[k][i%workers] += 2U*host[i];
  std::vector<uint32_t> shifted(workers);
  for (size_t i=0; i<count; ++i) shifted[i%workers] += 2U*host[i+1];

  cudaStream_t stream; cudaEvent_t start, end;
  check(cudaStreamCreate(&stream)); check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
  std::vector<uint32_t> actual(workers);
  std::puts("id,round,working_bytes,order,policy,window_ratio,offset_words,ms");
  const int rounds = timing ? 8 : 1;  // timed round 0 is a warm-up
  for (int round=0; round<rounds; ++round) {
    for (size_t j=0; j<samples.size(); ++j) {
      size_t id=(round+j)%samples.size();
      Sample s=samples[id];
      if (reserved) {
        check(cudaCtxResetPersistingL2Cache());
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr=input;
        attr.accessPolicyWindow.num_bytes=s.ratio ? window : 0;
        attr.accessPolicyWindow.hitRatio=s.ratio;
        attr.accessPolicyWindow.hitProp=cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp=cudaAccessPropertyNormal;
        check(cudaStreamSetAttribute(stream,cudaStreamAttributeAccessPolicyWindow,&attr));
      }
      displace<<<blocks,threads,0,stream>>>(other,sink,large);
      check(cudaGetLastError());
      check(cudaEventRecord(start,stream));
      launch(s,input+s.offset,sink,stream);
      check(cudaEventRecord(end,stream)); check(cudaEventSynchronize(end));
      float ms; check(cudaEventElapsedTime(&ms,start,end));
      check(cudaMemcpy(actual.data(),sink,workers*sizeof(uint32_t),cudaMemcpyDeviceToHost));
      int k=s.stripes==large ? 2 : s.stripes==mid ? 1 : 0;
      if (actual!=(s.offset ? shifted : expected[k])) {
        std::fprintf(stderr,"checksum failed: sample %zu\n",id); std::exit(2);
      }
      std::printf("%zu,%d,%zu,%s,%s,%.1f,%u,%.6f\n",id,round,s.stripes*stripe_bytes,
                  s.shift ? "near" : "far",policy_name(s.hint),s.ratio,s.offset,ms);
    }
  }
  check(cudaEventDestroy(start)); check(cudaEventDestroy(end)); check(cudaStreamDestroy(stream));
  check(cudaFree(input)); check(cudaFree(other)); check(cudaFree(sink));
}

int main(int argc, char** argv) {
  if (argc!=2 || (std::strcmp(argv[1],"probe") && std::strcmp(argv[1],"profile") && std::strcmp(argv[1],"time"))) {
    std::fprintf(stderr,"usage: access probe|profile|time\n"); return 1;
  }
  cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,0));
  std::fprintf(stderr,"%s sm_%d%d\n",prop.name,prop.major,prop.minor);
  if (!std::strcmp(argv[1],"probe")) probes();
  else cache_experiment(!std::strcmp(argv[1],"time"),prop);
}
