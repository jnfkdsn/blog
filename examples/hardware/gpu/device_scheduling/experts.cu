#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t e) {
    if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}
}
constexpr int K=64, threads=128, shared_bytes=32*1024;
struct Problem {int m,n,a,b,c;};
struct Work {Problem e[3]; int prefix[4],outputs;};
Work shapes(std::array<int,3> m,std::array<int,3> n){
    Work w{}; int a=0,b=0,c=0;
    for(int i=0;i<3;++i){
        w.e[i]={m[i],n[i],a,b,c};
        a+=m[i]*K;b+=n[i]*K;c+=m[i]*n[i];
        w.prefix[i+1]=w.prefix[i]+((m[i]+15)/16)*((n[i]+15)/16);
    }
    w.outputs=c;return w;
}
__device__ int read_cg(const int* address){
    int v;asm volatile("ld.global.cg.s32 %0,[%1];":"=r"(v):"l"(address):"memory");return v;
}
// strategy 0: one CTA/tile, 1: fixed stride, 2: shared task counter.
template<int strategy>
__global__ void grouped(const int* a,const int* b,int* c,Work w,int column_first,int* queue){
    __shared__ int claimed;
    int task=blockIdx.x;
    for(;;){
        if constexpr(strategy==2){
            if(threadIdx.x==0) claimed=atomicAdd(queue,1);
            __syncthreads();
            task=claimed;
        }
        if(task>=w.prefix[3]) return;
        int e=(task>=w.prefix[1])+(task>=w.prefix[2]);
        Problem p=w.e[e];
        int local=task-w.prefix[e], mt=(p.m+15)/16, nt=(p.n+15)/16;
        int tr=column_first?local%mt:local/nt, tc=column_first?local/mt:local%nt;
        int col=tc*16+threadIdx.x%16;
        for(int half=0;half<2;++half){
            int row=tr*16+threadIdx.x/16+8*half;
            if(row<p.m && col<p.n){
                int val=0;
                #pragma unroll 1
                for(int k=0;k<K;++k) val+=read_cg(a+p.a+row*K+k)*read_cg(b+p.b+k*p.n+col);
                c[p.c+row*p.n+col]=val;
            }
        }
        if constexpr(strategy==0) return;
        if constexpr(strategy==1) task+=gridDim.x;
        if constexpr(strategy==2) __syncthreads();
    }
}
__global__ void epilogue(int* c,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) c[i]+=3;
}
void launch(int strategy,int order,const int* a,const int* b,int* c,Work w,int workers,int* q,cudaStream_t stream){
    if(strategy==0) grouped<0><<<w.prefix[3],threads,shared_bytes,stream>>>(a,b,c,w,order,q);
    if(strategy==1) grouped<1><<<workers,threads,shared_bytes,stream>>>(a,b,c,w,order,q);
    if(strategy==2) grouped<2><<<workers,threads,shared_bytes,stream>>>(a,b,c,w,order,q);
    check(cudaGetLastError());
}
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}

int main(int argc,char** argv){
    const bool profile=argc>1 && !std::strcmp(argv[1],"profile");
    const bool trace=argc>1 && !std::strcmp(argv[1],"trace");
    cudaDeviceProp dev;check(cudaGetDeviceProperties(&dev,0));
    int resident;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,grouped<0>,threads,shared_bytes));
    int workers=resident*dev.multiProcessorCount;
    std::fprintf(stderr,"SM=%d CTA/SM=%d workers=%d\n",dev.multiProcessorCount,resident,workers);
    std::array<Work,3> work={shapes({255,113,47},{160,96,80}),shapes({287,113,47},{160,96,80}),shapes({4,3,1},{16,16,16})};
    auto largest=work[1]; auto p=largest.e[2];
    std::vector<int> av(p.a+p.m*K),bv(p.b+p.n*K),actual(largest.outputs);
    for(int i=0;i<int(av.size());++i) av[i]=(i*7+i/19)%17-8;
    for(int i=0;i<int(bv.size());++i) bv[i]=(i*3+i/23)%13-6;
    int *a,*b,*c,*q;
    check(cudaMalloc(&a,av.size()*4));check(cudaMalloc(&b,bv.size()*4));
    check(cudaMalloc(&c,actual.size()*4));check(cudaMalloc(&q,4));
    check(cudaMemcpy(a,av.data(),av.size()*4,cudaMemcpyHostToDevice));check(cudaMemcpy(b,bv.data(),bv.size()*4,cudaMemcpyHostToDevice));
    cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t start,end;check(cudaEventCreate(&start));check(cudaEventCreate(&end));
    for(int ix=0;ix<3;++ix){
        Work w=work[ix];
        std::vector<int> ref(w.outputs);
        for(auto e:w.e)for(int i=0;i<e.m;++i)for(int j=0;j<e.n;++j)
            for(int k=0;k<K;++k)ref[e.c+i*e.n+j]+=av[e.a+i*K+k]*bv[e.b+k*e.n+j];
        auto verify=[&](int bias){
            check(cudaMemcpy(actual.data(),c,actual.size()*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<int(actual.size());++i)
                if(actual[i]!=(i<w.outputs?ref[i]+bias:0x5a5a5a5a))std::exit(2);
        };
        if(!trace && ix!=2){
            for(int r=profile?0:-1;r<(profile?1:7);++r)for(int j=0;j<4;++j){
                int variant=(j+r+4)%4, strategy=variant<2?0:variant-1, order=variant==1;
                check(cudaMemsetAsync(c,0x5a,actual.size()*4,stream));
                check(cudaMemsetAsync(q,0,4,stream));
                check(cudaEventRecord(start,stream));
                launch(strategy,order,a,b,c,w,workers,q,stream);
                check(cudaEventRecord(end,stream));check(cudaEventSynchronize(end));
                float ms;check(cudaEventElapsedTime(&ms,start,end));verify(0);
                if(strategy==2){
                    int claims;check(cudaMemcpy(&claims,q,4,cudaMemcpyDeviceToHost));
                    if(claims!=w.prefix[3]+workers) return 3;
                }
                std::printf("tile,%d,%d,%d,%d,%d,%.6f\n",ix,r,variant,w.prefix[3],workers,ms*1000);
            }
        }
        if(profile||ix==0)continue;
        auto pair=[&](){
            launch(0,0,a,b,c,w,workers,q,stream);
            epilogue<<<(w.outputs+127)/128,128,0,stream>>>(c,w.outputs);
            check(cudaGetLastError());
        };
        check(cudaStreamSynchronize(stream));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        pair();
        cudaGraph_t graph;cudaGraphExec_t exec;
        check(cudaStreamEndCapture(stream,&graph));
        auto before=Clock::now();
        check(cudaGraphInstantiate(&exec,graph,0));
        std::printf("instantiate,%d,%.3f\n",ix,us(before,Clock::now()));
        int repeats=trace?1:16;
        for(int r=-1;r<(trace?1:9);++r)for(int j=0;j<2;++j){
            int graph_mode=(j+r+2)%2;
            check(cudaMemsetAsync(c,0x5a,actual.size()*4,stream));
            check(cudaStreamSynchronize(stream));
            check(cudaEventRecord(start,stream));
            auto t0=Clock::now();
            for(int k=0;k<repeats;++k){
                if(graph_mode)check(cudaGraphLaunch(exec,stream));else pair();
            }
            auto t1=Clock::now();
            check(cudaEventRecord(end,stream));check(cudaEventSynchronize(end));
            auto t2=Clock::now();
            float ms;check(cudaEventElapsedTime(&ms,start,end));verify(3);
            std::printf("submit,%d,%d,%d,%d,%.4f,%.4f,%.4f\n",ix,r,graph_mode,repeats,
                        us(t0,t1)/repeats,ms*1000/repeats,us(t0,t2)/repeats);
        }
        check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));
    }
    check(cudaEventDestroy(start));check(cudaEventDestroy(end));check(cudaStreamDestroy(stream));
    check(cudaFree(a));check(cudaFree(b));check(cudaFree(c));check(cudaFree(q));
}
