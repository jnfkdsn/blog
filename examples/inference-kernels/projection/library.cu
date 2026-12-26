#include <cublasLt.h>
#include <cuda_runtime.h>
#include <initializer_list>

// Column-major Y^T = W X^T. Keep every descriptor alive across repetitions.
struct Plan {
    cublasLtHandle_t h{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t cand[8]{};
    int count=0;
    size_t cap;
    ~Plan() {
        if(pref) cublasLtMatmulPreferenceDestroy(pref);
        if(w) cublasLtMatrixLayoutDestroy(w);
        if(x) cublasLtMatrixLayoutDestroy(x);
        if(y) cublasLtMatrixLayoutDestroy(y);
        if(op) cublasLtMatmulDescDestroy(op);
        if(h) cublasLtDestroy(h);
    }
};
#define CHECK(expr) do { int s = (expr); if(s) return -s; } while(0)
extern "C" int version_lt() { return cublasLtGetVersion(); }
extern "C" int init_lt(Plan* out, int m, int n, int k, size_t bytes) {
    auto& p = *out; // allocated by new_plan
    p.cap=bytes;
    CHECK(cublasLtCreate(&p.h));
    CHECK(cublasLtMatmulDescCreate(&p.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    auto tr = CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));
    CHECK(cublasLtMatrixLayoutCreate(&p.w,CUDA_R_16F,k,n,k));
    CHECK(cublasLtMatrixLayoutCreate(&p.x,CUDA_R_16F,k,m,k));
    CHECK(cublasLtMatrixLayoutCreate(&p.y,CUDA_R_32F,n,m,n));
    CHECK(cublasLtMatmulPreferenceCreate(&p.pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(p.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &bytes,sizeof(bytes)));
    CHECK(cublasLtMatmulAlgoGetHeuristic(p.h,p.op,p.w,p.x,p.y,p.y,p.pref,8,p.cand,&p.count));
    return p.count;
}
extern "C" Plan* new_plan() { return new Plan; }
extern "C" void free_plan(Plan* p) { delete p; }
extern "C" int info_lt(Plan* p, int idx, int* values) {
    auto& h = p->cand[idx];
    CHECK(h.state);
    int i=0;
    for(auto attr : {CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,
                     CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_STAGES_ID,
                     CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                     CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION}) {
        size_t size;
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&h.algo,attr,values+i++,sizeof(int),&size));
    }
    values[i]=int(h.workspaceSize);
    return 0;
}
extern "C" int call_lt(Plan* p, int idx, void* x, void* w, void* y,
                       void* space, cudaStream_t stream, int repeat) {
    float one = 1, zero = 0;
    for(int i=0; i<repeat; i++)
        CHECK(cublasLtMatmul(p->h,p->op,&one,w,p->w,x,p->x,&zero,y,p->y,y,p->y,
                             &p->cand[idx].algo,space,p->cap,stream));
    return 0;
}
