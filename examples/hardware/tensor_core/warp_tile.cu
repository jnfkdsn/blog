// nvcc -std=c++17 -O3 -lineinfo -arch=sm_89 warp_tile.cu -o warp_tile
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr,"%s\n",cudaGetErrorString(e));
    std::exit(1);
  }
}

struct Fragment {
  unsigned a[2][4], b[2][2];
};
using Output = float[2][2][4];

__device__ __forceinline__ void load4(unsigned (&a)[4], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void load2_trans(unsigned (&b)[2], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
      : "=r"(b[0]),"=r"(b[1]) : "r"(addr) : "memory");
}

template<bool permuted>
__device__ unsigned physical_k(unsigned m, unsigned k) {
  // Swap the two 16-byte segments in every second four-row group.
  if constexpr (permuted) return k ^ (((m >> 2) & 1u) << 3);
  return k;
}

template<bool permuted>
__device__ __forceinline__ void fill(Fragment& f, const __half (&a)[32][16],
                                     const __half (&b)[2][16][8]) {
  unsigned lane=threadIdx.x, q=lane/8;
  #pragma unroll
  for (int i=0; i<2; ++i) {
    unsigned m=16*i + 8*(q%2) + lane%8;
    load4(f.a[i],__cvta_generic_to_shared(&a[m][physical_k<permuted>(m,8*(q/2))]));
    load2_trans(f.b[i],__cvta_generic_to_shared(&b[i][lane%16][0]));
  }
}

__device__ __forceinline__ void outer(Output& d, const Fragment& f) {
  #pragma unroll
  for (int i=0;i<2;++i) {
    #pragma unroll
    for (int j=0;j<2;++j) {
      auto& c=d[i][j];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        : "r"(f.a[i][0]),"r"(f.a[i][1]),"r"(f.a[i][2]),"r"(f.a[i][3]),
          "r"(f.b[j][0]),"r"(f.b[j][1]));
    }
  }
}

constexpr int panels=3, K=16*panels;
template<bool prefetch, bool permuted>
__global__ void product(const __half* a, const __half* b, float* output) {
  __shared__ __align__(16) __half sa[panels][32][16], sb[panels][2][16][8];
  int lane=threadIdx.x;
  for (int index=lane;index<32*K;index+=32) {
    int m=index/K, k=index%K;
    sa[k/16][m][physical_k<permuted>(m,k%16)] = a[index];
  }
  for (int index=lane;index<K*16;index+=32) {
    int k=index/16, n=index%16;
    sb[k/16][n/8][k%16][n%8] = b[index];
  }
  __syncwarp();
  Output d{};
  Fragment f[2];
  if constexpr (prefetch) {
    fill<permuted>(f[0],sa[0],sb[0]);
    #pragma unroll
    for (int p=0;p<panels;++p) {
      if (p+1<panels) fill<permuted>(f[(p+1)%2],sa[p+1],sb[p+1]);
      outer(d,f[p%2]);
    }
  } else {
    #pragma unroll
    for (int p=0;p<panels;++p) {
      fill<permuted>(f[0],sa[p],sb[p]);
      outer(d,f[0]);
    }
  }
  #pragma unroll
  for (int i=0;i<2;++i)
    #pragma unroll
    for (int j=0;j<2;++j)
      #pragma unroll
      for (int h=0;h<4;++h) {
        int m=16*i+lane/4+8*(h/2), n=8*j+2*(lane%4)+h%2;
        output[16*m+n]=d[i][j][h];
      }
}

// Isolate one x4 load. Each word labels its logical row and word-in-row.
__global__ void bank_probe(int stride_words, bool permuted, unsigned* out) {
  __shared__ __align__(16) unsigned words[32*32];
  int row=threadIdx.x;
  int base=row*stride_words + (permuted ? (row/4%2)*4 : 0);
  for (int w=0;w<4;++w) words[base+w]=4*row+w;
  __syncwarp();
  unsigned frag[4];
  load4(frag,__cvta_generic_to_shared(&words[base]));
  for (int q=0;q<4;++q) out[4*row+q]=frag[q];
}

template<bool prefetch, bool permuted>
void check_product(const __half* a, const __half* b, float* out) {
  // Fill with NaNs so that a missed write cannot pass on a previous result.
  check(cudaMemset(out,0xff,32*16*sizeof(float)));
  product<prefetch,permuted><<<1,32>>>(a,b,out);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  for (int m=0;m<32;++m) {
    for (int n=0;n<16;++n) {
      float ref=0;
      for (int k=0;k<K;++k) ref+=__half2float(a[m*K+k])*__half2float(b[k*16+n]);
      if (out[16*m+n]!=ref) {
        std::fprintf(stderr,"D[%d,%d] mismatch\n",m,n);
        std::exit(2);
      }
    }
  }
  std::printf("permuted=%d prefetch=%d: all 512 outputs match\n",permuted,prefetch);
}

int main() {
  __half *a,*b;
  float* out;
  unsigned* words;
  check(cudaMallocManaged(&a,32*K*sizeof(__half)));
  check(cudaMallocManaged(&b,K*16*sizeof(__half)));
  check(cudaMallocManaged(&out,32*16*sizeof(float)));
  check(cudaMallocManaged(&words,128*sizeof(unsigned)));
  for (int i=0;i<32*K;++i) a[i]=__float2half((i*3+i/K)%11-5);
  for (int i=0;i<K*16;++i) b[i]=__float2half((i*5+i/16)%7-3);
  check_product<false,false>(a,b,out);
  check_product<true,false>(a,b,out);
  check_product<false,true>(a,b,out);
  check_product<true,true>(a,b,out);
  for (int variant=0;variant<5;++variant) {
    int stride=variant==4 ? 8 : 4<<variant;
    bank_probe<<<1,32>>>(stride,variant==4,words);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    for (int lane=0;lane<32;++lane)
      for (int q=0;q<4;++q)
        if (words[4*lane+q] != unsigned(4*(8*q+lane/4)+lane%4)) return 3;
    std::printf("probe: row pitch %d B, permuted=%d: all 128 words match\n",4*stride,variant==4);
  }
  check(cudaFree(a)); check(cudaFree(b)); check(cudaFree(out)); check(cudaFree(words));
}
