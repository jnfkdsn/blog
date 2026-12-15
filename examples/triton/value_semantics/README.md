# 块类型与广播观察

在blog根目录、Triton3.8.0环境执行：

```bash
python examples/triton/value_semantics/observe.py
```

默认离线SM89：10种有效程序生成TTIR/TTGIR/LLVM/PTX，3种预期失败保存真实错误。可用设备匹配SM89时添加`--check`，比较默认FP16、显式FP16、显式FP32求和和编译期/设备整数除法。完整参考结果在results/value_semantics。

输出保存至runs/value_semantics。改写练习可复制本脚本到同级临时目录后运行`--output`到自己的runs路径，不覆盖参考产物。有效程序的输入大小由源码固定：add/div/literal/sum为8元素，broadcast输出32个i32，整数division输入1个输出2个i32。只有`--check`中的四种场景实际启动GPU，其余记录是离线编译。
