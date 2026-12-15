# 地址与mask实验

在blog根目录的Triton3.8.0环境运行`python examples/triton/address_semantics/observe.py`，离线生成5份程序的TTIR/TTGIR/LLVM/PTX。添加`--check`使用SM89设备运行11组安全数值对照。

where反例只编译；其load要求八个地址都可读，不要以N小于8的分配运行它。其他输入约束：tile_tail起点非负、输出至少8元素；邻域单块1≤N≤8，输出区域按两种定义处理；脚本额外分配保护区检查写入边界。

默认输出runs/address_semantics，选定记录results/address_semantics。修改练习时复制脚本并将结果保存到自己的runs路径，避免覆盖教材参考。
