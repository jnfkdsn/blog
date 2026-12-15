# Pass 顺序与检查点

使用 Triton 3.8.0，固定源码 c01b6774b1865984607d89d89d3a10833de92037。
在 blog 根目录运行：

```bash
python examples/triton/pipelines/observe.py --input examples/triton/pipelines/transpose.mlir --output examples/triton/runs/pipelines-transpose
python examples/triton/pipelines/observe.py --input examples/triton/pipelines/row_major.mlir --output examples/triton/runs/pipelines-row-major
```

两个输入的源、目标各容纳1024个f32，基址16字节对齐，valid_cols 在0至32之间。脚本只离线编译，不访问GPU。

完整调用实际 NVIDIA 后端 make_ttir/make_ttgir/make_llir/make_ptx/make_cubin，并取得原生 PassManager 的队列文本；另外重放 TTGIR 前缀保存 P0–P3。最终二进制只记哈希，避免将可执行文件加入站点。输入哈希、版本、目标和配置写入 report.json。

结果中的共享内存是编译器 metadata；没有设备耗时或数值测试。不要把阶段输出与某个单独 Pass 输出混用。可自建另一个 TTIR 输入继续用同一脚本观察，临时结果默认进入 runs/。
