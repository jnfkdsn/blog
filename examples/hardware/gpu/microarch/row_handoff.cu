#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t e) {
    if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}
}
constexpr int width=128, rows=129;
__device__ unsigned reduce_warp(unsigned v) {
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
    return v;
}

template<bool normalize>
__global__ void row_handoff(const unsigned* input, unsigned* sums, float* result, int n) {
    __shared__ unsigned part[4], total_shared;
    int t=threadIdx.x, w=t/32, lane=t%32;
    int i=blockIdx.x*width+t;
    unsigned x=t<n?input[i]:0;
    unsigned partial=reduce_warp(x);
    if(lane==0) part[w]=partial;
    __syncthreads();
    if(w==0) {
        unsigned v=lane<4?part[lane]:0;
        unsigned total=reduce_warp(v);
        if(lane==0) {
            sums[blockIdx.x]=total;
            if constexpr(normalize) total_shared=total;
        }
    }
    if constexpr(normalize) {
        __syncthreads();
        if(t<n) result[i]=total_shared?float(x)/float(total_shared):0;
    }
}

int main(){
    std::vector<unsigned> h(rows*width);
    for(int t=0;t<width;++t){
        h[t]=t+1;
        h[(t+1)*width+t]=1;
    }
    unsigned *in,*sums;
    float *out;
    check(cudaMalloc(&in,h.size()*sizeof(unsigned)));
    check(cudaMalloc(&sums,rows*sizeof(unsigned)));
    check(cudaMalloc(&out,h.size()*sizeof(float)));
    check(cudaMemcpy(in,h.data(),h.size()*sizeof(unsigned),cudaMemcpyHostToDevice));
    for(int n:{0,1,31,32,33,101,128}) for(int norm:{0,1}) {
        check(cudaMemset(out,0xff,h.size()*sizeof(float)));
        check(cudaMemset(sums,0xff,rows*sizeof(unsigned)));
        if(norm) row_handoff<true><<<rows,width>>>(in,sums,out,n);
        else row_handoff<false><<<rows,width>>>(in,sums,out,n);
        check(cudaDeviceSynchronize());
        std::vector<unsigned> s(rows);
        std::vector<float> y(h.size());
        check(cudaMemcpy(s.data(),sums,rows*sizeof(unsigned),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(),out,h.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(int row=0;row<rows;++row){
            unsigned sum=0;
            for(int t=0;t<n;++t) sum+=h[row*width+t];
            if(s[row]!=sum) return 2;
            for(int t=0;t<width;++t){
                int i=row*width+t;
                if(norm && t<n){
                    float want=sum?float(h[i])/float(sum):0;
                    if(!(std::fabs(y[i]-want)<=1e-7f)) return 3;
                } else if(!std::isnan(y[i])) return 4;
            }
        }
        std::printf("n=%d broadcast=%d dense=%u all %d rows and tail sentinels match\n",n,norm,s[0],rows);
    }
    check(cudaFree(in));check(cudaFree(sums));check(cudaFree(out));
}
