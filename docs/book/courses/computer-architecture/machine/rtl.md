---
title: 从 RTL 波形辨认一次加载
description: 在上升沿两侧读控制状态和寄存器，对齐指令寄存器、地址、回应数据与提交记录。
keywords: SystemVerilog、RTL、时钟沿、波形、VCD、非阻塞赋值、仿真、采样
updated: 2026-12-31
pageClass: compact-tables
---

<script setup>
import CycleView from './CycleView.vue'
</script>

# 从 RTL 波形辨认一次加载

在[多周期整机图](./phases.md)中，选择 LW 的第 15 拍和第 16 拍，可以分别看到读回数据进入 `value` 和寄存器堆。打开波形时，最容易读错的一刻恰好是加载完成的那个沿。沿后 PC 已经变成 `100c`，阶段变成 F，指令寄存器里却可能仍是 `1008` 处的加载。到底该把这次写入算给谁？

## 从沿前信号判断本拍将更新哪些状态 {#先看时钟沿的左侧}

[多周期核](../../../../../examples/computer-architecture/processor/rtl/core.sv)把上一专题的[整数运算部件](../../../../../examples/computer-architecture/processor/rtl/word.sv)和[寄存器堆](../../../../../examples/computer-architecture/processor/rtl/registers.sv)接在一起。指令和数据存储由[试验台](../../../../../examples/computer-architecture/processor/tests/cpu.sv)提供。程序装入完成后的第一个执行沿编号为 1。

查看求和中的第一次加载，序号 2。下图读取的是[逐拍记录](../../../../../examples/computer-architecture/processor/results/loop.json)，由逐拍模型导出，运行时已与 RTL 的端口、提交和寄存器采样对齐。若要看内部线路和沿内的变化，可以按下文重新导出波形。

<CycleView />

第 9 拍处于 F。取指口已经能读到 `00052303`，IR 要到这个沿之后才保存它。第 10 拍 D 读出基址并形成顺序地址。第 11 拍 X 将 `2000` 存入地址寄存器。第 12 拍起，M 把地址和请求交给数据端口。

关键是最后两个沿。第 15 拍收到读出的 3，沿前 `phase=M`。看下面这段成功回应的更新。

```verilog
if (load) value<=rdata;
sent<=0;
phase<=W;
```

沿后 `value` 变成 3，阶段为 W。寄存器堆也看到了同一个沿，但它在沿前取到的写使能还是 0。**要等到第 16 拍，x6 才得到 3。** 那个沿之前，PC 仍为 `1008`，目的编号来自当前 IR，`write_reg` 为 1。沿后 PC 为 `100c`，控制器已回到 F，下一条指令还没有装进 IR。

## 为什么试验台要采两次

[试验台](../../../../../examples/computer-architecture/processor/tests/cpu.sv)在产生上升沿前，等待驱动信号与组合输出稳定，记下状态、请求、回应、写使能和待写结果。随后拉高时钟，等非阻塞赋值更新完毕，再读取 PC 与寄存器。这个次序能把“本沿承诺做什么”和“沿后实际留下什么”分开检查。

若只在沿后检查写使能，第 15 拍就可能看到它已经变成 1，第 16 拍反而变回 0。用这两个瞬间直接推断更新发生在哪个沿，会整整错开一拍。

```sh
python3 machine.py sum --wait 2 1 --seq 2 --vcd load.vcd
```

用波形查看器打开 `load.vcd`。沿着 `clk` 的上升沿，对读 `phase`、`pc`、`ir`、`req`、`grant`、`reply`、`rdata`、`value` 与 `write_reg`。阶段编码 F、D、X、M、W 依次为 0 到 4。波形从装入后开始，时间标尺还包含前面的复位与预置时间。寄存器数组的更新也可以对照逐拍比较程序检查。

试验台选择的时钟间隔仅用于安排仿真事件。上述检查说明第几个沿该写入，无法由此得出芯片在多少 MHz 下仍可工作。
