# Kernel 装载与启动观察

从工作区根目录、已激活GPU Python环境运行：

```bash
python blog/examples/triton/kernel_runtime/observe.py
```

Triton3.8.0/c01b6774b1865984607d89d89d3a10833de92037，sm89。复用target_toolchain的affine kernel，BLOCK256/4warp。先显式compile，再临时包装本进程utils.load_binary和utils.launch，finally恢复。

`report.json`记录一次装载、六次启动器请求（含CPU指针拒绝和Graph捕获），三次Graph replay不重复进入Python launcher。设备数值检查包括两个长度、独立stream、故意不足的grid和三次replay。输入/输出以编号记录，保留新旧张量引用避免allocator复用干扰观察。PTX/LLVM保存实际参数签名。

练习复制本文件后，把HERE保持为原实验目录以继续导入相邻target_toolchain/observe.py；只改两次常规调用的长度。结果用`--out blog/examples/triton/kernel_runtime/runs/lengths`保存。CPU张量反例在参数提取时拒绝，未提交无效设备访存。

实验不测时间，不修改上游或安装包。跨stream测试通过wait_stream和Event建立依赖，所有张量引用保留至设备同步完成。Graph捕获与回放使用固定输入输出地址，回放前在原存储更新数据。
