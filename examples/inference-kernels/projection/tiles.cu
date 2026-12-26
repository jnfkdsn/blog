#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

// All matrices are row major. Y = X W^T. Modes 0..3 take float, 4..7 half.
// The public driver checks shapes, storage and alignment before crossing this ABI.
__global__ void direct(const float* x, const float* w, float* y, int m, int n, int k) {
    int r = blockIdx.y * 16 + threadIdx.y, c = blockIdx.x * 16 + threadIdx.x;
    if (r >= m || c >= n) return;
    float v = 0;
    for (int t = 0; t < k; t++) v = fmaf(x[r*k+t], w[c*k+t], v);
    y[r*n+c] = v;
}

template<int R, int Pad>
__global__ void tiled(const float* x, const float* w, float* y, int m, int n, int k) {
    constexpr int B = R * 16;
    __shared__ float a[B][16], b[B][16+Pad];
    int u = threadIdx.x, v = threadIdx.y, id = 16*v + u;
    int r = B*blockIdx.y, c = B*blockIdx.x;
    float z[R][R] = {};
    for (int p = 0; p < k; p += 16) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            int q = id + 256*i, d = q / 16, h = q % 16;
            a[d][h] = r+d < m && p+h < k ? x[(r+d)*k+p+h] : 0.f;
            b[d][h] = c+d < n && p+h < k ? w[(c+d)*k+p+h] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 16; h++) {
            #pragma unroll
            for (int i = 0; i < R; i++) {
                #pragma unroll
                for (int j = 0; j < R; j++)
                    z[i][j] = fmaf(a[v+16*i][h], b[u+16*j][h], z[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < R; i++) {
        #pragma unroll
        for (int j = 0; j < R; j++) {
            int row = r+v+16*i, col = c+u+16*j;
            if (row < m && col < n) y[row*n+col] = z[i][j];
        }
    }
}

// A and physical W together have 64 rows. Two 16-byte copies per row.
struct alignas(16) Stage { half ab[64][24]; };
__device__ __forceinline__ void load(Stage& s, const half* x, const half* w,
                                     int r, int c, int m, int n, int k, int it) {
    int t = threadIdx.x;
    if (t < 128) {
        int row = t / 2, p = it*16 + 8*(t%2);
        int i = row < 32 ? r+row : c+row-32;
        const half* src = row < 32 ? x : w;
        bool ok = i < (row < 32 ? m : n) && p < k;
        unsigned dst = __cvta_generic_to_shared(&s.ab[row][8*(t%2)]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(ok ? src + i*k+p : src), "r"(ok ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ unsigned pair_at(const half* p) {
    unsigned bits;
    memcpy(&bits,p,sizeof(bits));
    return bits;
}
__device__ __forceinline__ void mma(Stage& s, int r, int c, int t, float* z) {
    unsigned a0 = pair_at(s.ab[r]+t),     a1 = pair_at(s.ab[r+8]+t);
    unsigned a2 = pair_at(s.ab[r]+t+8),   a3 = pair_at(s.ab[r+8]+t+8);
    unsigned b0 = pair_at(s.ab[32+c]+t),  b1 = pair_at(s.ab[32+c]+t+8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ int boundary(int i, int total, int parts) { return (long long)i*total/parts; }
__device__ int owner(int i, int total, int parts) { return ((i+1LL)*parts-1)/total; }

// Policy 0: whole output, 1: equal K partitions per tile, 2: contiguous Stream-K.
// Partial outputs occupy entire 32x32 tiles. There is one unused slot per aligned cut.
template<int Depth, int Policy>
__global__ void matrix(const half* x, const half* w, float* y, float* tmp,
                       int m, int n, int k, int cols, int steps, int total, int parts) {
    __shared__ Stage s[Depth];
    int id = blockIdx.x;
    int job = Policy==2 ? boundary(id,total,parts)
                        : (id/parts)*steps + boundary(id%parts,steps,parts);
    int stop = Policy==2 ? boundary(id+1,total,parts)
                         : (id/parts)*steps + boundary(id%parts+1,steps,parts);
    int lane = threadIdx.x%32, warp = threadIdx.x/32, g = lane/4, t = 2*(lane%4);
    int ar = (warp/4)*16 + g, bc = (warp%4)*8 + g, col = (warp%4)*8+t;
    while (job < stop) {
        int tile = job/steps, lo = job%steps, end = min(stop,(tile+1)*steps);
        int r = tile/cols*32, c = tile%cols*32;
        float z[4] = {};
        load(s[0],x,w,r,c,m,n,k,lo);
        for (int j = 0; j < end-job; ++j) {
            if (Depth==2 && j+1 < end-job) {
                load(s[(j+1)%Depth],x,w,r,c,m,n,k,lo+j+1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            mma(s[j%Depth],ar,bc,t,z);
            __syncthreads();
            if (Depth==1 && j+1 < end-job) load(s[0],x,w,r,c,m,n,k,lo+j+1);
        }
        int slot = Policy==2 ? tile+id : id;
        #pragma unroll
        for (int h=0; h<4; h++) {
            int u = ar+8*(h/2), v = col+h%2;
            if (Policy) tmp[slot*1024 + u*32+v] = z[h];
            else if (r+u<m && c+v<n) y[(r+u)*n+c+v] = z[h];
        }
        job = end;
    }
}
template<bool Stream>
__global__ void merge(const float* tmp, float* y, int m, int n, int cols, int steps,
                      int total, int parts) {
    int tile = blockIdx.x, r = tile/cols*32, c = tile%cols*32;
    int a = Stream ? tile+owner(tile*steps,total,parts) : tile*parts;
    int b = Stream ? tile+owner((tile+1)*steps-1,total,parts) : a+parts-1;
    for (int i = threadIdx.x; i < 1024; i+=256) {
        int u = r+i/32, v = c+i%32;
        if (u<m && v<n) {
            float z=0;
            for (int j=a; j<=b; j++) z+=tmp[j*1024+i];
            y[u*n+v]=z;
        }
    }
}
extern "C" int run(int kind, const void* x, const void* w, float* y, float* tmp,
                   int m, int n, int k, int parts, int repeat, int phase, cudaStream_t stream) {
    auto xf=(const float*)x, wf=(const float*)w;
    auto xh=(const half*)x, wh=(const half*)w;
    int cols=(n+31)/32, tiles=cols*((m+31)/32), steps=(k+15)/16, total=tiles*steps;
    dim3 block(16,16), grid((n+15)/16,(m+15)/16), big((n+63)/64,(m+63)/64);
    for (int i=0; i<repeat; i++) {
        if (phase!=2) switch(kind) {
          case 0: direct<<<grid,block,0,stream>>>(xf,wf,y,m,n,k); break;
          case 1: tiled<1,1><<<grid,block,0,stream>>>(xf,wf,y,m,n,k); break;
          case 2: tiled<4,0><<<big,block,0,stream>>>(xf,wf,y,m,n,k); break;
          case 3: tiled<4,1><<<big,block,0,stream>>>(xf,wf,y,m,n,k); break;
          case 4: matrix<1,0><<<tiles,256,0,stream>>>(xh,wh,y,tmp,m,n,k,cols,steps,total,1); break;
          case 5: matrix<2,0><<<tiles,256,0,stream>>>(xh,wh,y,tmp,m,n,k,cols,steps,total,1); break;
          case 6: matrix<2,1><<<tiles*parts,256,0,stream>>>(xh,wh,y,tmp,m,n,k,cols,steps,total,parts); break;
          case 7: matrix<2,2><<<parts,256,0,stream>>>(xh,wh,y,tmp,m,n,k,cols,steps,total,parts); break;
          default: return -1;
        }
        if (phase!=1 && kind==6) merge<false><<<tiles,256,0,stream>>>(tmp,y,m,n,cols,steps,total,parts);
        if (phase!=1 && kind==7) merge<true><<<tiles,256,0,stream>>>(tmp,y,m,n,cols,steps,total,parts);
    }
    return cudaGetLastError();
}
