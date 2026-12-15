#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static void check(cudaError_t s) {
    if (s != cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(s));
        std::exit(1);
    }
}
constexpr int nodes=1024, lanes=32, warps=96;
constexpr int iterations=4096;

__device__ __forceinline__ unsigned step(const unsigned* ring, unsigned pos) {
    unsigned next;
    asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(next) : "l"(ring+pos) : "memory");
    return next;
}
template<bool dual>
__global__ void chase(const unsigned* data, uint2* output, int count) {
    const unsigned lane=threadIdx.x;
    const unsigned* ring=data + blockIdx.x*nodes*lanes;
    unsigned a=lane, b=nodes/2*lanes+lane;
    #pragma unroll 1
    for (int k=0; k<count; ++k) {
        a=step(ring,a);
        if constexpr(dual) b=step(ring,b);
        else a=step(ring,a);
    }
    output[blockIdx.x*lanes+lane]=make_uint2(a,dual?b:a);
}

int main(int argc, char** argv) {
    const bool profile=argc>1 && !std::strcmp(argv[1],"profile");
    std::vector<unsigned> host(warps*nodes*lanes);
    std::mt19937 rng(978);
    for (int w=0; w<warps; ++w) {
        std::vector<int> order(nodes);
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin()+1,order.end(),rng);
        auto mid=std::find(order.begin(),order.end(),nodes/2);
        std::iter_swap(mid,order.begin()+nodes/2);  // Two opposed starting nodes.
        for(int n=0;n<nodes;++n)
            for(int l=0;l<lanes;++l)
                host[(w*nodes+order[n])*lanes+l]=order[(n+1)%nodes]*lanes+l;
    }
    unsigned* data;
    uint2* out;
    check(cudaMalloc(&data,host.size()*sizeof(unsigned)));
    check(cudaMalloc(&out,warps*lanes*sizeof(uint2)));
    check(cudaMemcpy(data,host.data(),host.size()*sizeof(unsigned),cudaMemcpyHostToDevice));
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    for(int round=profile?0:-2; round<(profile?1:9); ++round)
        for(int j=0;j<2;++j) {
            bool dual=((round+2+j)%2)!=0;
            int count=round==-2?19:iterations;
            check(cudaEventRecord(start));
            if(dual) chase<true><<<warps,lanes>>>(data,out,count);
            else chase<false><<<warps,lanes>>>(data,out,count);
            check(cudaGetLastError()); check(cudaEventRecord(stop)); check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            std::vector<uint2> result(warps*lanes);
            check(cudaMemcpy(result.data(),out,result.size()*sizeof(uint2),cudaMemcpyDeviceToHost));
            for(int w=0;w<warps;++w)
                for(int l=0;l<lanes;++l) {
                    auto advance=[&](int node,int hops) {
                        unsigned pos=node*lanes+l;
                        for(int k=0;k<hops%nodes;++k) pos=host[w*nodes*lanes+pos];
                        return pos;
                    };
                    unsigned a=advance(0,dual?count:2*count);
                    unsigned b=dual?advance(nodes/2,count):a;
                    uint2 v=result[w*lanes+l];
                    if(v.x!=a || v.y!=b) return 2;
                }
            std::printf("%d,%s,%d,%d,%.6f\n",round,dual?"dual":"single",count,warps*count*2,ms);
        }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
    check(cudaFree(out)); check(cudaFree(data));
}
