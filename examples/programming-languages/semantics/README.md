# 表达式、函数与操作语义

在 blog 仓库的 examples/programming-languages/semantics 目录使用 Python 3.10 以上运行，只依赖标准库。文件可以从已发布仓库整体取得。使用命令行逐步观察时，先执行 python3 进入交互环境，或将文章的 Python 片段另存为同目录下的脚本。

```sh
python3 examples.py
python3 examples.py --check
python3 -m unittest -v
```

- core/terms.py 用整数、布尔和元组表示抽象语法。提供自由变量、同时代换和显示函数。只接收构造器组成的合法语法树，let 是函数应用的缩写。
- core/small.py 做一次分解、局部规约和回填。trace 记录包含起点的路径，limit 限制归约次数。
- core/big.py 按定义环境构造闭包并递归求值，outcome 区分值、失败、卡住和预算耗尽。budget 统计访问规则的次数，与小步数不同。碰到原语 loop 直接报告预算不足。dynamic=True 是有意替换作用域规则的对照。readback 用于还原词法作用域下自由名字已绑定的闭包。动态对照不保存定义环境，outcome 原样返回其函数代码，里面可能有尚待调用者提供的自由名字。
- examples.py 运行文中的算例。results/traces.txt 是求值记录，results/walk.json 和 results/scopes.json 给网页提供步骤与调用环境数据。--check 比对保存结果，--write 才会更新这三份文本。
- tests/test_semantics.py 枚举第一章最多六节点、六种叶子的表达式，另测遮蔽、捕获、递归和函数返回值。这里只对给定的小程序做有限复验。Python 的栈深、整数打印位数和资源都有上限，不能把宿主异常当成语言的语义。

```python
from examples import sample, returned
from core.small import trace
from core.terms import show
from core.big import evaluate, readback

state, path = trace(sample)
for t in path:
    print(show(t))
print(state)
print(show(readback(evaluate(returned))))
```

闭包中保留普通值。课程导读中的赋值、引用、调用日志和机器整数溢出均不在本专题的执行范围内。
