---
title: 从 my.add 到 ODS、代码生成与方言注册
description: 沿着一条加法找到生成的操作类、方言初始化和工具入口。
keywords: 自定义方言、自定义操作、方言注册、ODS、TableGen、mlir-tblgen、DialectRegistry、Dialect、Operation Definition Specification
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 从 my.add 到 ODS、代码生成与方言注册

```mlir
%root = my.add %x, %z : i32
```

这条加法来自[一个有多处使用的函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/patterns.mlir)。它对两个 i32 做模 $2^{32}$ 的加法。已有 `arith.addi` 可以表达这种计算。我们在教学方言里再定义一次，为的是能把“懂得加零可以消去”这条知识从工具中完整取出，再一条一条加回来。

## 先读实例，再读定义

在 [MyOps.td](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td) 里找 `AddOp`。ODS 是 MLIR 用 TableGen 描述操作定义的方式。下面只重排了空白。

```tablegen
def AddOp : Op<My_Dialect, "add", [Pure]> {
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}
```

`My_Dialect` 的名字是 `my`，拼上短名得到 IR 里的 `my.add`。它的 C++ 命名空间是 `::mlir::my`。`lhs` 和 `rhs` 给两个操作数位置起了名字，和实例中选用的 `%x`、`%z` 无关。换一份输入文件，`getRhs()` 依旧读第二个位置。结果也只有一个。`assemblyFormat` 说明如何读写省略了引号的形式。两侧类型已限定为 i32，不用再给每个输入写一次。

`Pure` 让通用算法对效果和可推测性作出判断。这里没有写加法公式。把短名改成 `subtract`，这些字段仍足以描述减法的外形。决定行为的还有操作的语义说明、验证条件，以及[展开函数](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)中选用的 `arith::AddIOp`。表格定义本身不会推出恒等式 $x+0=x$。

## 哪一段代码真的进入了二进制

从[实验中心](../../../../../examples/labs/index.md#mlir)取整包，进入 `examples/mlir/scalar-compiler/dialect`。按[手册](../../../../../examples/mlir/scalar-compiler/dialect/README.md)设置 LLVM 20.1.8。后面几章的命令都以这个目录为起点。

```sh
python3 check.py --build
opt=../runs/dialect/course-opt
gen=../runs/dialect/dialect
"$opt" inputs/patterns.mlir --mlir-print-op-generic
```

沿着[构建文件](../../../../../examples/mlir/scalar-compiler/dialect/CMakeLists.txt)读，有三次容易混在一起的动作。

1. 构建时，`mlir-tblgen -gen-op-decls` 生成 `MyOps.h.inc`，能找到 `AddOp` 类和访问器。`-gen-op-defs` 生成 `MyOps.cpp.inc`，其中有解析、打印和验证等方法。`.inc` 文件由 [MyOps.h](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.h) 和 [MyOps.cpp](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp) 在相应的宏定义下包含进来。
2. 编译器把这些定义编成 `MyIR`，链接进 `course-opt`。链接解决了“调用这个 C++ 方法时，到哪里找实现”。仅此一步还没有给任何 MLIR 上下文登记操作。
3. 运行时，[驱动](../../../../../examples/mlir/scalar-compiler/src/driver.cpp)把注册表交给 `registerMy`，后者把 `MyDialect` 登记进去。上下文加载这个方言时执行 `MyDialect::initialize`。再看里面的 `GET_OP_LIST`，这次包含生成文件取得的是传给 `addOperations<…>()` 的类名列表。解析器才有办法按操作名查到刚才的定义。

普通的 `mlir-opt` 没有链接这个教学方言。把 `"$opt"` 换成它，即使允许未注册方言，也不能凭空读懂简写里的逗号和冒号。换成带引号的通用形式，情况会变得更有意思。
