# LLVM 地址优化归因参考结果

2026-12-03，使用 Triton 3.8.0 / c01b6774、配套 LLVM 5f07f818 离线生成。

- 三组步长 256/128/255 只改变原 pre-O3 输入的一处整数乘数。
- 每组保存完整前后 LLVM IR、单项 InstCombine 后经 llc 生成的 PTX、由真实指令提取的主机地址函数。
- 每组 1408 对 `(pid,t)`、每对两个下标，前后主机函数均与模 i32 的步长公式一致；包含有符号回绕附近的输入。
- pipeline 保存原 BLOCK=256 kernel 的真实完整 O3 取证，pre-O3 输入 SHA 与旧参考完全一致。五份 txt 是实际函数摘录，其间还执行其他 Pass；完整阶段文件保留模块信息。
- 未执行 GPU，也未新增性能或设备数值结论。地址切片的 CPU 检查不包含 load/store 的设备效果。

复现入口：`../../../target_toolchain/attribute_addresses.py`，具体命令见该实验 README。
