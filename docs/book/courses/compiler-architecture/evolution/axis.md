---
title: ONNX Softmax 的版本迁移与轴语义
description: 在两代算子规范中固定相同的 axis，找出校验成功却归一化范围不同的输入。
keywords: ONNX、opset、Softmax、Flatten、版本转换、算子规范
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import Axis from './Axis.vue'
</script>

# ONNX Softmax 的版本迁移与轴语义

有些升级更难定位。保留节点名称 `Softmax`，明确写上 `axis=1`，输入输出的形状也没改。只把模型导入的默认域算子集从 11 改成 13。三个模型都通过 ONNX 检查，运行时也都返回成功。

[实际第一项输出](../../../../../examples/compiler-architecture/evolution/results/onnx.txt)如下。每一项输入都是 0。

| 形状 | 原模型 11 | 只改到 13 | 经转换器升到 13 |
|---|---:|---:|---:|
| $[2,2]$ | 0.5 | 0.5 | 0.5 |
| $[1,2,2]$ | 0.25 | 0.5 | 0.25 |
| $[1,1,2]$ | 0.5 | 1 | 0.5 |
| $[1,2,1]$ | 0.5 | 0.5 | 0.5 |

## 同一个轴号给出了两种分组

[ONNX 的 Softmax 规范](https://onnx.ai/onnx/operators/onnx__Softmax.html)按版本列出了定义。看输入 $[B,L,D]$。版本 11 以给定轴为分界，把前面的维度合成行数，把从该轴开始的维度合成列数。`axis=1` 时，每个 $b$ 对应长度 $LD$ 的一行。位置 $(b,l,d)$ 的分母遍历所有 $(l',d')$。

版本 13 沿指定的**一条轴**做归一化。固定 $(b,d)$，只让 $l'$ 变化。每组有 $L$ 个数。这里两边都显式给了轴，因而可以排除默认值变化的干扰。

<Axis />

全零输入有一个好处。每组的指数项都等于 1，第一项的概率直接给出组大小的倒数。旧版得到 $1/(LD)$，新版得到 $1/L$。这也解释了二维测试为什么一直通过。在最后一轴分组时，两条定义恰好重合。

## ONNX 模型通过检查，为什么仍可能改变语义 {#为什么检查器会同意}

检查器收到一份声明使用算子集 13 的模型，看到一个在版本 13 中合法的轴。它可以验证这个模型自身的格式、类型与部分形状条件。它没有拿到迁移前的计算，自然无法知道生产者曾经要求把后两维放在一起。

这里同时存在两种版本号。[实验](../../../../../examples/compiler-architecture/evolution/migrate.py)把模型结构所用的 `ir_version` 固定为 8，改变的是 `opset_import` 中默认域的版本。前者规定怎样表示这份模型，后者参与决定节点是什么意思。可以对照 [ONNX 版本规则](https://onnx.ai/onnx/repo-docs/Versioning.html)查阅不同域各自的导入版本。

## 用新操作重现旧分组

ONNX 1.18.0 的[版本转换器](https://onnx.ai/onnx/repo-docs/VersionConverter.html)对这个三维输入给出了四个节点。`Shape` 保存原形状。`Flatten(axis=1)` 得到 $[B,LD]$，随后 `Softmax(axis=-1)` 沿最后一维归一化。`Reshape` 再把结果还原。

为什么这次能够恢复？把 $(l,d)$ 换成 $t=lD+d$。正尺寸下，这在 $[0,L)\times[0,D)$ 和 $[0,LD)$ 之间是一一对应，逆变换就是商和余数。新图的一组项既不漏也不重复，恢复形状又把每份概率放回原来的坐标。这里证明的是分组和数学结果。具体运行库若更换归约树，逐位结论要另查。

[实调](../../../../../examples/compiler-architecture/evolution/migrate.py)还用非均匀分数核对了数值。对同一个三维输入，`axis=1` 指向非末轴，转换后有上面的四个节点。`axis=2` 与 `axis=-1` 都指向末轴，两次转换各自只留下一个 `Softmax(axis=-1)`。节点数的区别来自分组是否需要重建，与轴编号的正负无关。
