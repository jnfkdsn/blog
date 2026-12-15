# Global scratch

```bash
python blog/examples/triton/global_scratch/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

工作区根目录，Triton3.8.0，sm89。省略`--check`仅执行原生Pass/编译。

- input.ttgir：两个申请、CTA内全局写读屏障、每CTA独立值。
- calls.mlir：private helper的两次调用，仅运行分配Pass。
- 结果allocated/lowered.mlir、kernel.llir/ptx：偏移到隐藏参数地址。
- report.json：元数据、三种网格的allocator回调、逐字节检查，四种两阶段归约。后者explicit partial与hidden scratch分别计数。
- `--alignment 256 --out blog/examples/triton/runs/scratch256`：局部练习。

自定义allocator保留所有张量直到GPU同步，退出时恢复原allocator。此实现用于解释生命期，不测分配性能。
