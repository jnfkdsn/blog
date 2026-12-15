# Tensor descriptors

```bash
python blog/examples/triton/descriptors/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

工作区根目录，固定Triton3.8.0。sm89/90/100各编译load/store，sm89才在本机运行。

- frontend.mlir：AST输出；ttir.mlir：后端整理后。
- sm89 expanded.mlir：原生descriptor→pointer变换。
- sm90/100 initial/encoded/tma.mlir：描述符布局与TMA协议的原生检查点。
- ttgir.mlir、kernel.llir/ptx：完整后端最终产物。
- report.json：资源、TMA指令、前端拒绝、12组sm89数值检查。

`--bn 16 --out blog/examples/triton/runs/desc16`改变块宽度。当前主例shape35×65、元素stride80、32×32tile，角落只含三个有效元素。GPU输入物理padding与外围guard均检查，load同时测试zero/nan。
