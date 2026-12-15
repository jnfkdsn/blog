# 成本模型与真实剪枝

```bash
python blog/examples/triton/cost_model/observe.py
```

从工作区根目录、Triton3.8.0课程Python运行，无需GPU。脚本从`../results/gemm_pipeline/report.json`读取已经保存的M1024/N1024/K512六轮GPU结果，不重新测量；从同目录GEMM实现读取候选参数。

计算三类量：有用输入输出字节、按program的逻辑重复访问、编译后资源的理想容量上限。500GB/s仅作为演示模型的共同有效速率，不是设备规格。调用实际`Autotuner.prune_configs`，先剔除非二次幂BM48，再按预测耗时保留top-k。

练习：`--top-k 1`或`--top-k 3`，并用`--out blog/examples/triton/cost_model/runs/top1`等目录保存。无需编译/运行GEMM；不得把本次模型输出表述为新GPU测量。
