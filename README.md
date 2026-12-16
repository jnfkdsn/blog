# AI Compiler 与 AI Infra 教材及可复现实验

[在线教材](https://jnfkdsn.github.io/blog/) · [课程目录](https://jnfkdsn.github.io/blog/book/courses/) · [实验中心](https://jnfkdsn.github.io/blog/book/labs/) · [源码与实验手册](./examples/README.md)

一条路线从源程序出发，追踪它怎样变成机器能执行的指令。另一条从模型和请求出发，研究计算、存储与调度如何影响系统行为。两条路线共用模型、输入和部分实验。可以顺着课程读，也可以拿一份实际的编译产物回到生成它的程序。

## 先跑一台小编译器

只需 Python 3.9 或更新版本，使用标准库。已有仓库时，从 `cd examples/traditional` 开始。也可以[只取这个实验包](https://jnfkdsn.github.io/blog/examples/labs/traditional.zip)，解压后从含 `examples` 的目录开始。

```sh
git clone https://github.com/jnfkdsn/blog.git
cd blog
cd examples/traditional
python3 -m toycc programs/shadow.toy --run true 10
python3 -m toycc programs/update.toy --run true 10
```

```text
shadow(true, 10)  result=10  calls=[7]
update(true, 10)  result=7  calls=[7]
```

两个函数都把 7 交给了外部函数。[第一份程序](./examples/traditional/programs/shadow.toy)在分支里声明了一个新的 x，[第二份](./examples/traditional/programs/update.toy)改写的是原来的 x。沿树执行和沿控制流图执行都要保留这个区别。用 `python3 -m toycc --emit ssa programs/update.toy --method idf` 再看一遍，找出出口从两条路接收不同值的位置。

- **自己构造编译器**　[项目路线](https://jnfkdsn.github.io/blog/book/labs/traditional.html)贯穿第 1–23 章，连接三次阶段实践。[独立包](https://jnfkdsn.github.io/blog/examples/labs/workshop.zip)可以从[扫描源码](./examples/traditional/workshop/README.md)写到 SSA，也能直接选一张图做[数据流、支配和重命名](./examples/traditional/workshop/BRIDGE.md)。
- **观察模型执行**　从[八条短报的概率](./examples/language-models/text/README.md)开始，或在 CPU 上[跟踪一次生成](./examples/workloads/decoder/README.md)，把每步的缓存结果与完整前缀重算对齐。
- **研究编译器输出**　[编译产物对读](./docs/book/labs/artifacts.md)把 LLVM IR、MLIR、Triton 和 Inductor 的生成代码与输入、命令和版本放在一起。只读记录无需 GPU。

[参考工程](./examples/traditional/README.md)给出各模块的源码入口，[复现手册](./examples/traditional/GUIDE.md)列出命令和预期结果。自己实现时，建议把代码放进自己的项目，单独保存版本和测试。

## 按目录查找

| 目录 | 里面有什么 |
|---|---|
| [docs/book](./docs/book/) | [AI Compiler](https://jnfkdsn.github.io/blog/book/compiler/) 与 [AI Infra](https://jnfkdsn.github.io/blog/book/infra/) 的学习路线、正式课程、项目实践 |
| [examples](./examples/) | 配套程序、输入、小模型和筛选过的结果。每个实验单元的 README 记录环境与命令 |
| [docs/notes](./docs/notes/) | TVM、Triton、Inductor、GPU、NPU 等专题与源码阅读 |
| [scripts](./scripts/) | 课程导航、实验打包、复现和站点检查 |

`results/` 保存参考快照。把自己的结果放在各实验目录的 `runs/`，新测量记下工具版本、目标、输入与参数。部分旧专题沿用采集时的目录和工具链，优先按单元手册复现。语言统计包含实验源码、输入和[逐项选取的编译产物](./.gitattributes)。批量输出和性能报告仍可阅读。

## 在本地阅读和检查

只跑实验不需要构建网站。在仓库根目录构建网站需要 Node.js、npm 和 Python 3.10+，发布环境使用 Node.js 24。

```sh
npm ci
npm run dev
```

浏览终端给出的 `/blog/` 地址。开发服务启动时会刷新静态下载，修改实验源文件后需重新运行 `node scripts/publish-examples.mjs` 或重启服务。

```sh
node scripts/reading-order.test.mjs
npm run build
python3 -B scripts/check_site.py
```

构建会重新生成实验包，逐包核对文件并运行标准库可以完成的入口检查。需要额外工具或设备的实验按[实验手册](./examples/README.md)单独验证。站点、脚本和配套实验都从这个仓库构建，无需作者的其他工作区。
