// CUDA 12.4. Keep both input allocations and every intermediate alive.
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void checked(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define OK(expr) checked((expr), __LINE__)

__global__ void project(const int *x, int scale, int *r) { *r = *x * scale; }
__global__ void shift(const int *r, int *u) { *u = *r + 3; }
__global__ void square(const int *r, int *v) { *v = *r * *r; }
__global__ void join(const int *u, const int *v, int *y) { *y = *u + *v; }

int main() {
    cudaStream_t a,b;
    OK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    OK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    cudaEvent_t ready,done;
    OK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    OK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    int *mem;
    OK(cudaMalloc(&mem, 6*sizeof(int)));
    int *x=mem, *alt=x+1, *r=x+2, *u=x+3, *v=x+4, *y=x+5;
    auto put = [&](int *addr, int value) {
        OK(cudaMemcpy(addr,&value,sizeof(int),cudaMemcpyHostToDevice));
        OK(cudaDeviceSynchronize());
    };
    auto read = [&]() {
        int z;
        OK(cudaMemcpy(&z,y,sizeof(z),cudaMemcpyDeviceToHost));
        return z;
    };
    put(x,2); put(alt,5); put(y,-91);
    int *p=x, k=2;
    cudaGraph_t g;
    OK(cudaStreamBeginCapture(a,cudaStreamCaptureModeGlobal));
    project<<<1,1,0,a>>>(p,k,r);
    OK(cudaEventRecord(ready,a));
    OK(cudaStreamWaitEvent(b,ready));
    shift<<<1,1,0,a>>>(r,u);
    square<<<1,1,0,b>>>(r,v);
    OK(cudaEventRecord(done,b));
    OK(cudaStreamWaitEvent(a,done));
    join<<<1,1,0,a>>>(u,v,y);
    OK(cudaStreamEndCapture(a,&g));
    int captured=read();

    size_t n=0,m=0;
    OK(cudaGraphGetNodes(g,nullptr,&n));
    OK(cudaGraphGetEdges(g,nullptr,nullptr,&m));
    assert(n==4 && m==4);
    std::vector<cudaGraphNode_t> nodes(n),src(m),dst(m);
    OK(cudaGraphGetNodes(g,nodes.data(),&n));
    OK(cudaGraphGetEdges(g,src.data(),dst.data(),&m));
    auto label = [](cudaGraphNode_t node) {
        cudaKernelNodeParams t{};
        OK(cudaGraphKernelNodeGetParams(node,&t));
        if (t.func==(void*)project) return 0;
        if (t.func==(void*)shift) return 1;
        if (t.func==(void*)square) return 2;
        assert(t.func==(void*)join);
        return 3;
    };
    cudaGraphNode_t first=nullptr, last=nullptr;
    for (auto node : nodes) {
        if (label(node)==0) first=node;
        if (label(node)==3) last=node;
    }
    assert(first && last);
    cudaGraphExec_t exec;
    OK(cudaGraphInstantiate(&exec,g,0));
    OK(cudaGraphUpload(exec,a));
    OK(cudaStreamSynchronize(a));
    int uploaded=read();
    auto run = [&](cudaGraphExec_t instance) {
        OK(cudaGraphLaunch(instance,a));
        OK(cudaStreamSynchronize(a));
        return read();
    };
    int before=run(exec);
    p=alt; k=3;
    int rebound=run(exec);
    put(x,4);
    int inplace=run(exec);
    cudaKernelNodeParams params{};
    OK(cudaGraphKernelNodeGetParams(first,&params));
    void* args[] = {&p,&k,&r};
    params.kernelParams=args;
    OK(cudaGraphExecKernelNodeSetParams(exec,first,&params));
    int updated=run(exec);
    cudaGraphExec_t other;
    OK(cudaGraphInstantiate(&other,g,0));
    int original=run(other);

    // Changing the template topology is a different operation.
    cudaGraphNode_t extra;
    OK(cudaGraphAddEmptyNode(&extra,g,&last,1));
    cudaGraphExecUpdateResultInfo info{};
    cudaError_t err=cudaGraphExecUpdate(exec,g,&info);
    if (err!=cudaErrorGraphExecUpdateFailure) OK(err);
    assert(info.result==cudaGraphExecUpdateErrorTopologyChanged);
    cudaGetLastError();  // consume the expected failure
    int retained=run(exec);
    assert(captured==-91 && uploaded==-91 && before==23 && rebound==23);
    assert(inplace==75 && updated==243 && original==75 && retained==243);
    int version;
    OK(cudaRuntimeGetVersion(&version));
    std::printf("{\"runtime\":%d,\"edges\":[",version);
    for (size_t i=0;i<m;i++)
        std::printf("%s[%d,%d]",i?",":"",label(src[i]),label(dst[i]));
    std::printf("],\"values\":[%d,%d,%d,%d,%d,%d,%d,%d],\"rejected\":\"topology\"}\n",
                captured,uploaded,before,rebound,inplace,updated,original,retained);
    OK(cudaGraphExecDestroy(other)); OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(g)); OK(cudaFree(mem));
    OK(cudaEventDestroy(done)); OK(cudaEventDestroy(ready));
    OK(cudaStreamDestroy(b)); OK(cudaStreamDestroy(a));
}
