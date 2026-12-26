---
title: LLVM 循环强度削弱与目标机寻址代价
description: 对比索引步长 3 和 2 的真实后端记录，追到 x86-64 的指针递增和比例索引。区分静态指令、动态求值与运行时间。
keywords: LLVM、LoopStrengthReduce、LSR、x86-64、寻址模式、寄存器压力、代价模型、依赖链
---

# LLVM 循环强度削弱与目标机寻址代价

在 [stride 的四轮记录](../../../../../examples/program-analysis/placement/results/stride.txt)里，乘法从 4 次减少到 1 次。加法仍是 8 次。原来每轮有 `3*i` 后的加一和 `i` 的加一，现在是一次初值加一、三次递推加三和四次 `i` 加一。这样的计数可以证明程序做了哪些工作。它还没有回答处理器怎样做这些工作。

## 同一条乘法在哪一步消失

拿[上一章留下的 LLVM 循环](../motion/maintenance.md)做一次追踪。输入是每隔三个 `i32` 读一项的 [kernel.ll](../../../../../examples/program-analysis/placement/kernel.ll)，目标是 x86-64，工具为 LLVM 14.0.0。这里要认的是 `%offset = mul i64 %i, 3`。`%bias` 的乘法已移到循环外。

先看 [lift.ll](../../../../../examples/program-analysis/placement/results/lift.ll)，再看单独运行 `opt-14 -passes='loop-reduce'` 得到的 [reduced.ll](../../../../../examples/program-analysis/placement/results/reduced.ll)。这次两份文本相同。若停在这里，很容易认为后端仍要每轮乘三。

让 `llc-14 -mcpu=generic -O2` 从同一份 `lift.ll` 出发，分别在 `loop-reduce` 前后打印 IR。[后端记录](../../../../../examples/program-analysis/placement/results/backend.txt)的前半仍有下标乘法和地址计算，后半出现了这三条指令。

```llvm
%lsr.iv = phi i32* [ %scevgep, %loop ], [ %p, %pre ]
%value = load i32, i32* %lsr.iv, align 4
%scevgep = getelementptr i32, i32* %lsr.iv, i64 3
```

初值是指针 `%p`，更新沿 `i32` 前进三个元素。原来的 `%i` 和 `%j` 仍负责循环控制。这里能把变化定位到这次后端调用的前后两个观察点。两次运行的流水线和目标环境不同，仅凭输出无法把差别归因给某一个内部选项。

这条地址更新也在最后一轮执行。但这里的 [getelementptr](https://releases.llvm.org/14.0.0/docs/LangRef.html#getelementptr-instruction) 没有 `inbounds` 标志，只形成地址，不读取下一项。末轮的结果不再交给加载。不能用这个例子为前面会立即报溢出的教学加法开脱。

## 把步长从三个元素改成两个

[脚本](../../../../../examples/program-analysis/placement/llvm.sh)还会只改一处乘数，再走同样的 LICM 和后端步骤。比较循环内与寻址有关的汇编。

```asm
# 三个 i32
movl  (%rdi), %ecx
addq  $1, %r8
addq  $12, %rdi

# 两个 i32
movl  (%rdi,%r8,8), %ecx
addq  $1, %r8
```

[第一份](../../../../../examples/program-analysis/placement/results/lift.s)让 `%rdi` 每轮增加 12 字节。[第二份](../../../../../examples/program-analysis/placement/results/scale2.s)把 `%rdi` 留在基址，用已有的计数器 `%r8` 和比例 8 直接寻址。x86-64 的这种比例索引可以编码 1、2、4、8，没有 12。步长变小改变了可选的指令形式。若对第二份也坚持手写一条指针递推，反而可能额外维护一个跨轮值。

## 寻址模式、寄存器压力与跨轮依赖

多一个派生递推，就可能多一个在回边两侧都活跃的值。它可能占用寄存器，并引入“等上一轮算好再前进”的依赖。若能用现成的计数器和一条机器寻址模式满足访问，这些代价未必合算。若多个访问共享同一个递推基址，只差能放进指令的常量偏移，维护一个新指针又可能同时替代多个索引式。

这也是三个章节中代价问题逐渐变化的地方。PRE 在固定图上比较每条路径的求值与保存范围。LICM 允许在零次路径上多做无害的工作。强度削弱进一步改变了每轮使用的运算以及跨轮依赖。要作速度判断，还需要具体输入的行程分布、完整循环的指令和寄存器分配，以及在目标设备上的测量。这里保留的是生成记录，没有测出哪个版本跑得更快。
