# 前端创建与 TTIR 整理

在 blog 根目录使用 Triton 3.8.0：

```bash
python examples/triton/ast_frontend/observe.py
```

输出默认写入 `examples/triton/runs/ast_frontend/`，可用 `--output` 改为其他目录。三个成功版本分别采用 FP32 输入、i32 输入和 constexpr n=3；第四个程序故意写 `pointer + 0.5`，保存预期前端诊断。

`ast.txt` 来自实际 `JITFunction.parse()`；`frontend.mlir` 是 `ASTSource.make_ir` 刚返回的程序；`optimized.mlir` 是同一模块经过实际 NVIDIA `make_ttir` 后的程序。两个 IR 文件均使用原生无调试位置打印器，包含可直接交给固定 `triton-opt` 的完整模块。未生成二进制或执行 GPU。

参考产物在 `../results/ast_frontend/`。在副本中修改表达式或 signature，可以观察 AST 形状相同而类型分派不同，以及前端创建和后续删除/合并的区别。
