---
title: 分支合流后的条件释放
description: 沿 scf.if 的两条路径跟踪同一个结果，推导何时归还分配、何时保留外部输入。
keywords: scf.if、条件释放、ownership indicator、memref.dealloc
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 分支合流后的条件释放

[`@choose`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/owner.mlir) 只有一次读，放在两条路径汇合以后。外部数组 X 的首项是 6，参数 v 是 19。

```mlir
%a = scf.if %take -> (memref<4xi32>) {
  %t = memref.alloc() : memref<4xi32>
  memref.store %v, %t[%z] : memref<4xi32>
  scf.yield %t : memref<4xi32>
} else {
  scf.yield %x : memref<4xi32>
}
%p = memref.load %a[%z] : memref<4xi32>
```

`z` 是 0。新分配只有第 0 格已初始化，外部也只读这一格。若在第一条路径末释放 t，合流后的读就过晚。若一律在读完 a 后释放，走第二条路径时又会释放调用者的 X。

## 让分支多交出一位信息

[单独运行所有权分析](../../../../../examples/mlir/tensor-compiler/buffers/results/responsibility.mlir)后，`scf.if` 的类型变成 `(memref<4xi32>, i1)`。两个区域末尾各出现一次 `bufferization.dealloc`。把上一节的三个列表代进去。

| 出口 | 候选及条件 | 保留项 | 交给合流处 |
|---|---|---|---|
| then | t 的基底，真 | t | t，真 |
| else | 空 | x | x，假 |

第一行保留了新分配。第二行的 `dealloc retain (%arg0 …)` 看似什么都没做，却产生了有用的假值。外层在读取之后，才把参数的基底和选中的基底一起列为候选。参数的条件永远为假。选中的基底由分支返回的第二项控制。

## 从责任值推回控制条件

新产生的布尔量在 then 取真，在 else 取假，恰好就是 `take`。这解释了[最终 IR](../../../../../examples/mlir/tensor-compiler/buffers/results/release.mlir) 为什么重新变成单一的 MemRef 结果。读取后留下的是以下代码，简写了元数据提取操作的其他结果。

```mlir
// %base_buffer 来自选中视图的 memref.extract_strided_metadata
scf.if %arg1 {
  memref.dealloc %base_buffer : memref<i32>
}
```

`%arg1` 是原来的 `take`。实调时两条路径各返回 19 和 6，新增分配数为 1 和 0，函数退出时均不再持有内部对象。两次结果都正确依然不足以说明释放正确。漏掉这个 `if`，19 也能读出来，但分配将一直留下。
