# Warp specialization 分区与交接

Triton 3.8.0，commit `c01b6774b1865984607d89d89d3a10833de92037`。目标 SM100，输入 FP16，输出 FP32，64×256 与 256×64 相乘。脚本只离线编译，不启动 GPU。

工作区根目录、课程 Python 环境：

```bash
python blog/examples/triton/warp_specialization/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --out blog/examples/triton/warp_specialization/runs/stages3
python blog/examples/triton/warp_specialization/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --stages 2 --out blog/examples/triton/warp_specialization/runs/stages2
python blog/examples/triton/warp_specialization/protocol_model.py
```

每组包含关闭/开启分工的两套结果：

| 文件 | 内容 |
|---|---|
| `ttir.mlir`、`before.mlir` | 块级程序、分工前的矩阵与 TMEM 表示 |
| `partitioned.mlir` | 工作归属属性 |
| `aref.mlir` | 生产/消费完成关系 |
| `barriers.mlir` | shared 槽、barrier 与异步完成 |
| `regions.mlir`、`automatic.mlir` | 独立分区与自动 pass 的输出 |
| `pipelined.mlir`、`optimized_warps.mlir` | 区内流水与分区 warp 数 |
| `ttgir.mlir`、`allocated_warps.mlir` | 最终布局、warp ID 分配 |
| `kernel.llir`、`kernel.ptx` | LLVM 与 PTX；编译器同时生成目标二进制 |
| `report.json` | shared、TMEM、分区数量和启动线程数 |

参考结果在 `../results/warp_specialization/`，含三阶段主例与 `stages2/report.json` 对照。协议模型独立枚举小规模生产/消费状态，不执行 PTX，也不替代 Blackwell 数值或性能验证。
