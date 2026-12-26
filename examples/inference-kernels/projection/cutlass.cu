// SM80 tensor-op templates built for SM89. X and W are row-major, Y = X W^T.
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/version.h>

template<int T>
using Kernel = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<T,T,32>,
    cutlass::gemm::GemmShape<T/2,T/2,32>,
    cutlass::gemm::GemmShape<16,8,16>,
    cutlass::epilogue::thread::LinearCombination<float,4,float,float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3,8,8>;

template<int T>
int dispatch(const void* x, const void* w, float* y, int m, int n, int k, cudaStream_t stream) {
    using H = cutlass::half_t;
    using Op = Kernel<T>;
    typename Op::Arguments args({m,n,k}, {static_cast<const H*>(x),k},
        {static_cast<const H*>(w),k}, {y,n}, {y,n}, {1.f,0.f});
    Op op;
    auto ok = op.can_implement(args);
    if (ok != cutlass::Status::kSuccess) return int(ok);
    if (Op::get_workspace_size(args)) return -1;
    return int(op(args,nullptr,stream));
}

extern "C" int cutlass_version() { return CUTLASS_VERSION; }
extern "C" int storage_bytes(int tile) {
    return tile == 64 ? sizeof(Kernel<64>::GemmKernel::SharedStorage)
                      : sizeof(Kernel<128>::GemmKernel::SharedStorage);
}
extern "C" int launch(int tile, const void* x, const void* w, float* y,
                      int m, int n, int k, cudaStream_t s) {
    if (tile == 64) return dispatch<64>(x,w,y,m,n,k,s);
    if (tile == 128) return dispatch<128>(x,w,y,m,n,k,s);
    return -2;
}
