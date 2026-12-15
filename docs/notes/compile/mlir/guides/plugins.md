---
order: 80
title: 插件注册与动态方言的边界
updated: 2026-11-24
---

# 插件注册与动态方言的边界

[版本升级](./bytecode)的工具将 my 方言直接编译进可执行文件。插件允许已有 mlir-opt 加载新的方言和 Pass，从而复用宿主的解析、调度与输出能力。

本章先让同一份 `my.shift` 在标准工具中可读，再加载一个可观察的 Pass。之后区分原生插件与 IRDL 动态定义：两者都能扩展工具，但提供能力的方式不同。

## 1. 加载前缺少什么

标准 mlir-opt 读取：

```text
%y = my.shift %x {offset = 5 : i64} : i32
```

会报告没有找到 my 方言。文本中的前缀只能告诉 parser 应寻找哪个方言，不能自动创建操作定义。

将同一份 MyDialect/ShiftOp 的 C++ 实现编译成共享模块 MyPlugin.so，并向工具提供 Dialect 插件入口，就可以在解析前填入 Registry：

```cpp
extern "C" DialectPluginLibraryInfo mlirGetDialectPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "MyDialect", LLVM_VERSION_STRING,
          [](DialectRegistry *registry) {
            registry->insert<my::MyDialect>();
          }};
}
```

加载器找到约定的 C 符号，读取版本和回调，再调用回调完成注册。

## 2. 从注册到解析与验证

加载选项为：

```text
mlir-opt input.mlir --load-dialect-plugin=MyPlugin.so
```

实际工具随后能打印 my.shift，并运行它的 verifier。读取上一章的旧 Bytecode 时，还会调用同一方言附带的版本接口，将 bias 升级为 offset。

这条过程说明插件提供的是已有 C++ 方言实现：操作定义、接口和版本逻辑都来自共享模块。普通操作没有因为“动态加载”而绕开验证。

Registry 记录可加载能力，Context 在需要时实例化方言。加载共享库、注册方言和解析具体操作是三个相关但不同的动作。

## 3. Pass 插件注册另一类能力

本工程另有一个 Module Pass：运行后添加 `my.plugin_seen` 单元属性。它不改变目标计算，只让插件的实际执行可见。

Pass 插件入口的回调注册这个 Pass：

```cpp
extern "C" PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "MyPass", LLVM_VERSION_STRING,
          []() { PassRegistration<Mark>(); }};
}
```

加载两个入口并运行 `builtin.module(my-plugin-mark)` 后，输出为：

```text
module attributes {my.plugin_seen} {
  func.func @answer() -> i32 {
    %c37_i32 = arith.constant 37 : i32
    %0 = my.shift %c37_i32 {offset = 5 : i64} : i32
    return %0 : i32
  }
}
```

注册使 pipeline parser 认识 Pass 名称；只有 pipeline 实际包含它，属性才会出现。Dialect 插件也可以主动注册 Pass，但本例将两条回调分开，便于观察能力从哪里进入宿主。

## 4. 动态库仍受构建契约约束

插件加载器先检查 MLIR_PLUGIN_API_VERSION。入口版本不匹配时返回 Error，由调用方处理后报告加载失败。

这个版本号用于检查插件入口结构。插件使用的 MLIR C++ 类型、RTTI/assertions 和链接配置仍需与宿主匹配，因此本例将宿主与插件放在同一个 LLVM 构建环境中。

这里的 Linux 共享模块使用宿主导出的 MLIR 符号。其他平台需按 LLVM CMake 的共享或静态链接方式配置，再检查宿主实际加载行为。

## 5. IRDL 动态定义的不同路径

如果需求只是动态声明一个操作的结构与约束，可以使用 IRDL，把定义本身表示成 IR。例如：

```text
irdl.dialect @my {
  irdl.operation @add {
    %i = irdl.is i32
    irdl.operands(lhs: %i, rhs: %i)
    irdl.results(result: %i)
  }
}
```

`%i` 表示 i32 类型约束。加载定义后，工具识别 generic 形式的 my.add，并按约束检查两个输入和一个结果。

IRDL 加载结构约束后，还需提供计算语义、效果、fold 和 lowering，优化器才能使用相应能力。allow-unregistered-dialect 仅让工具容纳未知操作，IRDL 则为工具增加可执行的约束检查。

[领域扩展中的 IRDL](../dialects/extensions/irdl)会用实际动态加载及错误类型对照进一步说明。IRDL 与原生插件可以服务不同阶段：前者便于动态定义和约束原型，后者可提供完整 C++ 方言、Pass 及接口实现。

## 6. 选择扩展方式

若要部署一个包含自定义分析、lowering 和接口的成熟方言，可选择静态集成或匹配宿主构建的原生插件。若要探索操作 schema、按数据加载约束，IRDL 更直接。

选择时应先确定要交付的能力：仅能读取结构，还是还需要验证、优化事实、版本升级和执行链。把这些契约写清楚，比把所有方式都称为“动态方言”更有助于排查缺失环节。

## 依据与实践

固定入口：[DialectPlugin](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Tools/Plugins/DialectPlugin.h)、[PassPlugin](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Tools/Plugins/PassPlugin.h)、[官方 standalone 插件](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/mlir/examples/standalone/standalone-plugin)。

[24 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/24-bytecode-plugins)保留实际加载、标记输出、版本升级与错误入口版本检查。这里验证同版本本机 Linux 插件，不承诺跨版本或跨平台二进制兼容。
