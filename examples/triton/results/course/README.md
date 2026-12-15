# 完整课程的选定参考结果

记录时间：2026-12-01。统一基线见 [baseline.json](../../baseline.json)，生成代码见 [course/](../../course/kernels.py)。主线 Triton 3.8.0，commit `c01b6774b1865984607d89d89d3a10833de92037`；GPU 为 RTX 4060 Laptop sm_89。

- `compile_summary.json`：三组显式目标离线编译的参数、资源、指令标志和全部产物哈希。
- `numerical_cpu.json` / `numerical_cuda.json`：12 组 CPU 解释器与 GPU 数值对照，输入契约和容差写在 observe.py。
- `frontend_summary.json`：BLOCK=128/256 的编译观察。
- `gluon_summary.json`：同布局与跨布局复制的离线观察；本轮未执行这些 Gluon kernel。
- `native_summary.json`：原生 `triton-opt` 执行的 6 个正反例。
- `bench_1024x1024.json`：Softmax 三配置、五轮交替计时及资源。每轮由 do_bench 预热 50ms、测量 100ms；值以工具返回的毫秒数记录。
- `*_excerpt.txt`：从实际 TTGIR/PTX 选出的结构行，省去位置信息与无关内容，属于非完整模块摘录。

完整临时输出保存在 `examples/triton/runs/course/`，可按实验 README 重新生成。本目录保存可供正文和读者核对的有限材料，学习者实验结果另行记录。
