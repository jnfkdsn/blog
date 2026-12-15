# 缓存策略对照

从 blog 根目录、Triton 3.8.0 环境执行：

```bash
python examples/triton/cache_policy/observe.py
python examples/triton/cache_policy/observe.py --gpu
```

正文位于 `docs/notes/compile/triton/semantics/cache_policy.md`。输入沿用 load_store 的带 -7 尾部填充复制，只修改 load 的 cache/eviction 属性。四种有效配置为 ca、cg、cs，以及单独的 evict_last。

脚本复用 `../load_store/observe.py` 的编译函数。默认只离线编译，`--gpu` 要求 sm_89，检查1 MiB/64 MiB输入的复制结果并轮换次序计时。每个测量使用同一对缓冲区，未强制清空缓存，未采集硬件流量。结果保存在 `runs/cache_policy`；参考产物在 `results/cache_policy`。

在本次工具链中，显式ca与evict_last同时设置被ptxas拒绝。有效第四组不设置cacheModifier，单独观察淘汰策略的实现。
