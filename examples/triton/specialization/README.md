# JIT 特化与缓存

```bash
python examples/triton/specialization/observe.py
python examples/triton/specialization/observe.py --check
```

在 blog 根目录、固定 Triton 3.8.0 环境运行。离线模式生成 BLOCK=128/256 的 TTIR/TTGIR；`--check` 在 SM89 上记录九次实际调用的参数分类、属性、kernel hash、编译入口事件和数值检查。`--output` 指定结果目录，默认 `examples/triton/runs/specialization/`。

每次脚本使用并自动清理一个独立的临时磁盘缓存，不清理环境中的共享缓存。磁盘复用实验只清空本次进程中 `copy` 的 kernel 字典；监听器在结束时恢复。记录中的 `compile_events=[]` 表示这次调用未进入 `compiler.compile`；事件中的 `disk_cache_hit=True` 表示进入后直接取回已有产物。warmup 的输出哨兵也被检查。

任务副本应保存到另外的目录。主例结果位于 `../results/specialization/`；没有编译延迟或 GPU 性能测量。
