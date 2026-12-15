#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @add_one(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<128xf32, #blocked>
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %1 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %2 = tt.addptr %1, %0 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %3 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %4 = tt.addptr %3, %0 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %5 = tt.load %4 : tensor<128x!tt.ptr<f32>, #blocked>
    %6 = arith.addf %5, %cst : tensor<128xf32, #blocked>
    tt.store %2, %6 : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

{-#
  external_resources: {
    mlir_reproducer: {
      pipeline: "any(tritongpu-combine-tensor-select-and-if,tritongpu-allocate-warp-groups{instrumented=false},convert-scf-to-cf{allow-pattern-rollback=true},gluon-inline,allocate-shared-memory-nv{compute-capability=89 ptx-version=88},triton-tensor-memory-allocation,triton-nvidia-check-matmul-two-cta,triton-nvidia-gpu-proxy-fence-insertion{compute-capability=89},triton-nvidia-gpu-tmem-barrier-insertion,convert-triton-gpu-to-llvm{compute-capability=89 enable-concurrency-sanitizer=false ptx-version=88},initialize-ws-cluster-barriers{compute-capability=89 ptx-version=88},llvm.func(canonicalize-llvm-ir),cse,convert-warp-specialize-to-llvm,convert-nv-gpu-to-llvm,canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},cse,symbol-dce,convert-nvvm-to-llvm,enable-line-info)",
      disable_threading: false,
      verify_each: false
    }
  }
#-}
