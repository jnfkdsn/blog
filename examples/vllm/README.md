# vLLM 推理引擎与编译实现

第 1–4 章跟踪一次生成如何经过引擎，第 5–9 章追踪每批输入与 KV 页的分配、共享和回收，第 10–15 章进入 Model Runner V2，复查 Qwen3 的模型前向、采样和批次差异。第 16–19 章沿同批请求复原提前提交、撤销、迟到结果与引擎失败。第 20–25 章打开编译与 CUDA Graph，追踪程序复用、数值和执行期状态。第 26–27 章换用 Qwen3.5-2B，研究混合模型的页池和前缀恢复。第 28–30 章回到 Qwen3-1.7B，验证语法掩码、投机解码与停止后的历史。第 31–32 章检验一项图分派修改，复查性能和服务回归。第 33–37 章实际接入外部权重，运行嵌入、重排、图文、适配器与四位模型。以下命令在 `examples/vllm` 下运行。可以先读留存记录，再决定是否需要安装 vLLM。

## 第 1–4 章，在 CPU 上检查请求与交付

Python 3.10 或更高，仅需标准库。保留解释器的断言检查。

```bash
python3 read.py
python3 read.py 2 --delta-mib 18
python3 read.py 3
python3 read.py context
python3 read.py 4
python3 read.py rows
```

- 第一条默认读第 1 章。对照 [高层输出](results/entry/first.txt)，逐次检查模型输入是否真能从已知编号取出，核对核心新增与前端累计。
- 第 2 章读取首层权重比较结果、页池和映射记录，重算容量。`--delta-mib` 只调整预热后的预算，固定物理粒度与保留上限。比较 `17` 和 `18`。
- 第 3 章先沿 `pair` 的两个子请求恢复两份续写，然后在四次独立运行中核对前端与核心的请求归属。`rows` 单独显示同进程混批时的位置、槽、页和取行。`context` 比较两次聊天请求的完整输入与真正提交的生成上限。
- 第 4 章查看异步输出、跨词元停止、HTTP 断连和重试。进程内事件按各自记录的顺序排列。对照 `stream/front.txt` 与 `stream/core.txt` 时先找 `uid`。`python3 read.py 4 --root runs` 只需 `runs/stream` 下的一对文件。程序要求看到旧请求离开核心活动集合、相关决定完成确认（包括空结果）、重试的确认与前端接收一致，以及新流的响应编号与结束标志。`reopen` 和重试具有相同输入。生成编号相同时，程序还会比较拼接后的增量文字和 HTTP 客户收到的文本。另报空闲块增量和槽位复用时机。若显示“未观察到槽位提前复用”，这次采集没有覆盖该种交错。

`python3 read.py all` 依次执行这些分析。程序不会启动模型或发出网络请求。可以复制 [results/entry](results/entry) 改动副本，使用 `--root 副本路径` 读取。根目录下应直接是 `single` 等运行目录。

### 原始记录的含义

每个 `.txt` 事件文件按行存储 JSON，`first.txt` 是单独的程序输出。`i` 在各文件内从 0 编号。前端文件与核心文件即使 `pid` 相同也独立编号。`seq` 由观察程序按调度顺序赋给决定，用来找回同一份决定的执行与确认。它不等于前端第几次调用，也没有时长单位。

| 目录 | 内容 |
|---|---|
| `single` | 同进程、同步调度。`front.txt` 兼收核心、装载和实际输入事件。先跟踪 A，再请求两条续写 |
| `budget` | 只检查自动容量路径。`front.txt` 包含预热前后的两次映射计算 |
| `local-sync`、`mp-sync`、`local-auto`、`mp-auto` | 分别记录前端和核心。先交 A、B，B 结束后再交 C，全部完成后交 D。`auto` 保留调度默认选择 |
| `rows` | 单独的同步运行。复制设备张量到 CPU 便于检查，不用来测量性能 |
| `stream` | 生成器、慢消费者、停止串、回环 HTTP、聊天模板。两份记录通过完整内部号对照 |
| `context` | 只改变上下文上限，重发 `stream` 中的聊天请求。`read.py context` 需要同时有这两组记录 |
| `practice` | 独立实践的一组新请求。自行阅读 [前端](results/entry/practice/front.txt)、[核心](results/entry/practice/core.txt)和[配置](entry/practice.json)。分析程序不处理这一组 |

`send` 是进入提交调用，`accepted` 表示已在核心登记。`scheduled`、`submit`、`runner_return`、`confirmed` 分别标记作出调度决定、调用执行、运行器返回和调度器处理输出。`slots` 表示主机当前记录的请求槽，`free` 为空闲块数。不要用包装函数返回代替 GPU 完成。`received` 在前端输出处理前，`yield` 在消费者读到一份结果后。`asgi_write` 记录应用发送调用返回，`sse` 在客户端解析事件后。没有设备时间线。

## 第 5–9 章，在 CPU 上重建每轮调度

[第二组记录](results/schedule)也只需 Python 3.10 及以上的标准库，不要用 `-O` 跳过断言。第一次可以只跟一条请求。运行第一行，找到 B 的三段提示。再运行第二行，检查位置 46 处于哪一页、送入了哪个槽。

```bash
python3 schedule/read.py 5
python3 schedule/read.py 6 --case chunk
python3 schedule/read.py 6 --case share
python3 schedule/read.py 7
python3 schedule/read.py 6 --case together
python3 schedule/read.py 8
python3 schedule/read.py 9 --case pressure --detail
python3 schedule/read.py 9
```

[阅读程序](schedule/read.py)接受 `--case 文件名去掉后缀` 和 `--root 记录目录`。第 9 章可加 `--detail` 展开每次失败的容量检查、驱逐、决定后的队列、Q 的设备输入区间和交付内容。`python3 schedule/read.py all` 读取这一专题的全部正文样本。阶段实践单独提供[输入](schedule/exercise.json)和[留存记录](results/schedule/investigate.txt)，阅读程序不分析实践题。

| 文件名 | 保持或改变的条件 |
|---|---|
| `chunk`、`wide` | 同三条请求，行数预算 32 或 64。B 分段计算，C 在第一轮后才提交 |
| `share` | 共享时原页仍在用、已经释放、提示恰好填满页、改首项或隔离标记 |
| `together` | 让 `share` 的 X 和 Y 同一轮进入，检查 Y 在前的张量布局和 X 写入的共享页 |
| `scores` | 先预热，再对比从头计分、默认读取策略和显式启用前缀读取的两个相邻起点 |
| `fifo`、`window` | 同一组计分请求能否被排序探测选中。准入窗口分别为 0 和 2 |
| `arrival`、`protect` | 旧前缀可能被新请求覆盖，改变接纳顺序，比较两条请求合计工作量 |
| `pressure`、`cold`、`extra`、`margin` | 两条长请求同时增长。基准、关闭前缀缓存、增加页数、留出水位 |
| `late`、`equal`、`sweep1`、`sweep4`、`sweep7` | 第三轮后加入 R，先区分队列规则与优先级，再改变 R 的长度 |
| `strict`、`loose` | 加长 Q，关闭前缀缓存。比较检查完整输入与只检查当前块 |

### 怎样从文件复原执行过程

每行一条 JSON，`t` 从第 1 轮调度开始计数。`add` 写在两次调度之间，`t` 表示已完成的轮数，开头为 0。一次运行内用 `add` 的 `uid` 和 `name` 对齐内部请求与前端输出。位置、设备行号和槽号都从 0 开始。

- 从 `before` 看进度与队列。`probe` 是排序估计，`lookup` 才是准备接纳时的查找。`allocate` 同时保存分配前后的页池，`given` 为 `null` 表示失败，`[]` 表示成功但无须新增页。`evict` 发生在分配内部，比这次分配的返回记录更早。
- `decision` 同时保留消息和发出后的请求状态。将 `new` 的整表与以后各轮 `delta` 的新增页拼起来，按 `inputs.uids` 与 `offsets` 找回设备上的位置、输入编号、块表、写入槽与取行索引。
- `sample_logits` 记录采样路径的词表投影，`prompt_logits` 记录提示计分路径的投影，并另算目标词的对数概率。`settled` 在调度器处理模型返回之后，`deliver` 在前端输出处理之后。`end` 是请求全部结束时的池状态。

[核对程序](schedule/check.py)从消息和已知编号重建每轮输入，用完整的词元前缀和隔离标记检查每个命中页的身份，按引用恢复空闲页集合，重算排序探测、准入条件、分配前后引用与写入槽，比较对外命中统计与首次成功准入，把采集时独立计算的分数与前端逐项对照。假如一次检查失败，先保留原记录，找到最早的分歧。这些判断只适用于本组的同步、单缓存组、普通文本生成和单请求提示计分。检查不要求不同批形的结果逐位相等。

## 第 10–15 章，从请求状态追到生成结果

[第三组记录](results/runner)可直接用 Python 3.10 及以上标准库阅读。命令在本目录运行，保留断言。

```bash
python3 runner/read.py 10
python3 runner/read.py 11
python3 runner/read.py 12
python3 runner/read.py 13
python3 runner/read.py 14
python3 runner/read.py 15
```

- 10　先看 [pressure](results/runner/pressure.txt) 的 Q 在第 2、5、6 轮的位置。再查 [chunk](results/runner/chunk.txt) 的 B。打印的两对区间都不含右端点。第一个区间沿请求自身定位，第二个区间沿本批排列定位。最后三列是第一行 KV 槽、候选编号与有效数。
- 11　查看[排序实验](results/runner/classify.txt)和实际取行。每种分段分别给出请求数和行数。记录来自 [classify.py](runner/classify.py) 调用固定版源码，装载模拟状态，不执行投机前向。执行 `read.py` 不需要 vLLM。
- 12　[layer](results/runner/layer.txt) 保留首层参数分段、两次前向的局部对照、首层头 0 的注意力权重和最终词表得分。`checkpoint_files` 是完整模型的文件总数，`reference_files` 是首层独立复算打开的文件。每个节点的 `pair` 是实际值和参照值各自末行的前三个分量。`relative` 用全部所比较的行。`reread` 从实际 KV 重算末行，`vocab` 用模型末尾真实隐藏行做独立投影。其余首层参照从磁盘张量对完整序列重算。标准库命令只能复核记录，重新计算完整张量需运行 [layer.py](runner/layer.py) 所在的采集流程。
- 13　[together](results/runner/together.txt) 与 [flashinfer](results/runner/flashinfer.txt) 先查预热后的空闲槽，再看同一批共享页如何被首层使用。`write` 为首层 K、V 写入后的逐项检查。`forward` 是首层实际元数据，FlashInfer 的 `view` 按工作区是否共用同一存储和布局编号，限本进程内比较。`devices` 为单步设备活动计数，`kernels` 只留名字匹配的部分。程序由长度、块表推导页索引偏移和末页长度。
- 14　对照 [raw](results/runner/raw.txt) 与 [processed](results/runner/processed.txt)。`choice` 保留八个高分项和必要时额外的被选项，列出过滤前后分数。被排除的分数记为 `null`。`logp` 是对两份完整张量各自独立计算的被选项对数概率。`reply.targets` 直接取前端返回的累计编号和相应对数概率。命令验证有效行与实际分数，支持集足够小时另从留存列重新归一化。
- 15　[neighbors](results/runner/neighbors.txt) 以单独 B 为参照，`comparison.stages` 中四项为最大绝对差、末行最大绝对差、有差异的行数、首个不同的局部行号（相同时为空）。`history` 沿各自块表读回 28 层缓存，按层给出最大差和不同的位置数。先从本次行表找出 B 的预测行，再从块表计算它在每一层需要取回的历史位置。`pair` 按两组名字和步次直接比较，共九对，每对两步。`stages` 在这里仅给每处最大绝对差，`kv` 逐层保存最大差，`columns` 统计不同的词表列，`tv` 是用 FP32 softmax 估算的总变差。`vocabulary` 另存 `solo` 和 `n15` 首步的不同列、其余列的指数和、两种精度下的概率变化与独立投影结果。标准库按共同分母合并相同分数的列，复算这对极小的距离。`common` 两步都限制只能发 12095，应查看限制之前的分数。[scores](results/runner/scores.txt) 单独重做第 8 章。两组均有 `isolated`，例如 `33@16` 为总行数 33、真实输入从第 16 行开始，值是全部真实行和末行的最大绝对差。`swap` 只在副本中替换末层的预测行。

默认读随书记录，程序会打印实际路径。加 `--case` 只需要一份同名的 `.txt` 记录，`--root` 指向保存记录的目录，文件不足时会提示缺失，不从随书目录补齐。例如只有 `together.txt` 时用 `python3 runner/read.py 13 --case together --root runs/runner`。这能复查一个后端，比较两个后端仍需两份结果。

| 章 | `--case` 可选组名 |
|---|---|
| 10 | `pressure`、`chunk` |
| 11 | `classify`、`chunk` |
| 12 | `layer` |
| 13 | `together`、`flashinfer` |
| 14 | `raw`、`processed` |
| 15 | `neighbors`、`scores` |

不加 `--case` 会复查该章所有组，`python3 runner/read.py all` 顺次复查六章。[核对程序](runner/read.py)按同步无草稿路径重建有效输入与累计输出。每组会先读预热后的空闲槽数组 `available.free`，再按实际登记和删除顺序重建槽号。除上述特殊事件外，[观察器](runner/tracing.py)沿用第 5–9 章的事件含义，`release` 记录处理删除前后两个映射，`gather.idx` 按批内顺序给出持久槽。文件中的内部请求号只在本次运行中使用。设备读取用于核对数据，记录不含性能结论。

[独立实践三](runner/exercise.json)与[未解读记录](results/runner/exercise.txt)单列。可以按 `t` 和 `event` 分段查看，分析程序不处理这份实践。

## 第 16–19 章，在 CPU 上重建在途批次

[读回程序](overlap/read.py)只需 Python 标准库。每个命令都能直接使用随书记录。

```bash
python3 overlap/read.py 16 --case duo --detail
python3 overlap/read.py 16
python3 overlap/read.py 17 --case alternate --detail
python3 overlap/read.py 17
python3 overlap/read.py 18 --case pressure --detail
python3 overlap/read.py 18
python3 overlap/read.py 19
```

在汇总行里，`+2` 表示调度决定 2，`-1` 表示确认决定 1，`+6ø` 是没有输入行的第六份决定。`--detail` 展开同一轮的安排、执行后槽号、取回结果、实际发布与返回。`all` 一次检查四章。只读自己的数据时加 `--root runs/overlap`，缺文件会报错。只采集一组可以用 `--case` 单独检验。

| 记录 | 可以改变或比较的条件 |
|---|---|
| [duo](results/overlap/duo.txt) | A、B 同批。`held` 取 Runner 临时前向状态中的请求名，`pages` 来自调度器的页引用 |
| `serial`、`pair`、`deep`、`pace` | 一份提示，分别观察同步、异步深度 2、深度 3、深度 2 且间隔 3 的增量交付 |
| `chunk`、`limit`、`early` | 55 行提示分块、只要一项、遇到 6602 停止 |
| `grammar`、[alternate](results/overlap/alternate.txt) | 四位数字与指定字符串 9X8Y。后者还保留每步允许的词表编号 |
| `pressure`、`enough`、`reset` | 17 页、18 页与首批提交后强制清空前缀缓存 |
| `cancel`、[reuse](results/overlap/reuse.txt) | 三个时间点的同名撤销，再关闭前缀缓存，让两个长提示重用页 |
| [failure 前端](results/overlap/failure/front.txt)、[核心](results/overlap/failure/core.txt)、[restart](results/overlap/restart/front.txt) | 前端等待超时、Worker 局部注入错误、两条请求退出与新进程恢复服务 |
| [boundaries](results/overlap/boundaries.txt) | 调用发行版方法，替换块池、消息队列和时钟，验证末步判断、延迟还页与 RPC 时限 |

[批次观察点](overlap/capture.py)把内部编号换成 `add` 中的短名。`i` 是本文件中的记录顺序，`seq` 为每次调度决定编号。`queue` 最早一批在左边。`schedule` 拍在本次进入执行器之前，`confirm` 拍在调度器更新后、前端接收前。`requests` 内的 `known/computed/flight/reserve/steps/stale` 分别指已知长度、已安排长度、在途输入、输出占位、贡献占位的步数与其中来自旧进度的输入行数。`device` 是在每批执行期间留存、最后才读取的快照。`writes` 是 KV 写入槽，`slots` 是请求状态槽，二者独立。`main_ready` 查询采集器在设备状态快照后添加的标记。取回事件 `read` 对应异步采样结果，直接前向返回和零行决定没有这个标记。

故障记录的前端和核心分别计数。先按进程和内部请求号配对，再看通知、等待和退出。`failure` 模拟可控的 Worker 异常，`restart` 是另起一次进程，不自动重启。独立实践需要在自己的副本中写一处行为改动和回归测试，读回程序不替读者判定自己的补丁。

`duo` 的两批计算分别保存了 `execute.pages`。按 `seq` 对到 `device` 后，逐行查请求、逻辑页和页内偏移，复算物理写槽。若把第二批 A 的写槽 64 改成 48，页内偏移仍为零，但那时页 3 还属于 B。其他没有保存当批页表的记录只能核对槽号范围、偏移和批内唯一性。

## 第 20–25 章，用编译产物和批次记录定位变化

以下命令只读 [results/compile](results/compile)，Python 3.10 及以上标准库即可，不加载权重或编译缓存。每一章都可以单独复查。

```bash
python3 compile/read.py 20   # 行数、投影、动态形状与写后读
python3 compile/read.py 21   # 子图编号、两种切分名
python3 compile/read.py 22   # 独立子图、整模、设备活动、交叉历史
python3 compile/read.py 23   # 缓存身份、子产物去重、重启
python3 compile/read.py 24   # 图选择、数值定位、后段裁剪
python3 compile/read.py 25   # 页表、重放输出、失败与后继
python3 compile/read.py all
```

也可按问题单独核对。运行 `python3 compile/read.py --case fusion`，或把 `fusion` 换成表中任一项。默认读取随书摘要，另存了一套相同结构的完整记录时，可用 `python3 compile/read.py 25 --root /path/to/results/compile` 逐章读回。

| `--case` | 单独汇总需要的原始组 | 可核对的现象 |
|---|---|---|
| `reuse` | `cold warm` | 编译次数、子产物与 AOT 装载、设备捕获和两行分数 |
| `fusion` | `on heads` | 显式头数干预前后的匹配与后继分数 |
| `padding` | `cold wide` | 固定首批 33 行，去掉 64 行规格后分数和选择如何变化 |
| `history` | `copy foreign` | 固定续写输入，对照页内容、返回编号、最高分集合和完整分布 |
| `cross` | `on heads cross-on cross-heads` | 分别固定当前计算、前缀来源，比较四组后继 |

先看 `cold.json`。`pair0` 将 A、B 同批输入，`pair1` 继续 A，`one0/one1` 处理单项提示 D 和后继，`next0` 让新请求复用 A，追加固定的 6602。`desc` 依次为模式、准备行数、请求容量、统一查询长度、有效 LoRA 数和微批数。`answers` 记录命中数、累计生成编号与完成标记。`buffers` 对本进程看到的张量首地址编号。`parts` 每项为子图号、是否单独处理、所选算子。`counters` 拍于启动后，`final` 拍于五步之后。

`backbone.txt` 和 `versions.txt` 是原图与两代引擎的首层切片。`before/edit/after.txt` 分别为同一首段在形状干预前、干预后和 Pass 后的 FX。`matcher.txt` 来自另一次单独的 PIECEWISE 诊断。`generated.txt` 是两份生成包装器的关键行。`reuse.json` 来自另一次显式头数的冷构建，记录各普通段编译序号、是否提前返回、返回对象编号。`index.json` 给出各段的键、源码与配置摘要、程序字节数。`trace-on.txt` 与 `trace-heads.txt` 是首批设备活动，列为相对开始时间、时长（均为微秒）、资源号与活动名。`timeline.json` 另存不带跟踪的整步耗时，单位为纳秒，分位值以毫秒表示。

`numerics.json` 中每行与 cold 对齐，`within` 比较同一运行的 pair1 与 next0，斜线分隔的条目另行比较两种前向的 next0。`B` 固定取 12095 和 26081 两列，`kv_changes` 为 A 逐层 K 和 V 的差异个数与最大绝对差，`page_hash` 为 A 首次写入与后继消费后所见的第一页。`top` 是两行分数各自的离线 `argmax`，`joint_max` 保留两行各自的全部并列编号。`next_scores` 摘录 11、220、323 三列，`next_top2` 记录全词表最高的两项（并列按编号升序）。实际返回值另读 `next0.answers.append`。`layers.json` 在每个观察点保存全批改变项数、最大绝对差和 B 改变项数。首次差异不等于唯一差异来源。设备测量值和这些数值摘要来自原始运行，离线命令复核关联与算术，无法从摘要还原全部分数或重新计时。

## 第 26–27 章，从混合页池追到下一步预测

以下命令只用 Python 标准库。`read.py` 默认读取 `results/hybrid/` 的七份记录。只想看一个问题时可以分开运行。

```bash
python3 -B hybrid/read.py 26
python3 -B hybrid/read.py 26 --mib 264
python3 -B hybrid/grid.py
python3 -B hybrid/read.py lookup
python3 -B hybrid/read.py branch
python3 -B hybrid/read.py scores
python3 -B hybrid/read.py all
```

- `26` 从层配置、步长和偏移复算物理分配。改显存预算只重算块数与估计值，实测预算是 240 MiB。
- `grid.py` 独立枚举四页时的可恢复集合。`lookup` 再与实际管理器的穷举记录对照，查看五页反例和三种复制条件，再比较先查整页后截短和从较低上限重新查找。
- `scores` 会检查 `restore_audit` 中的私有页号、六对张量和其余复制页，核对两步的管理器块表和恢复请求的 GPU 块表 `device_tables`，并交叉检查相对 `hit` 和 `cold` 的各项距离。随书数据还要求差异落在指定六层，恢复后两次预测都逐项相等。用 `--root` 指向自己的采集时只核对实验条件和摘要自洽，报告实测差异。要对拷走的记录同样检验随书结论，可加 `--check-reference`。仅凭摘要无法重算完整分布，保留了原始 `.f32` 文件时可重跑 `scores.py`。
- `branch` 比较开关前后每段计算的起止位置、复制方向与命中范围。`copy_views` 为各层槽的复制区间摘要，采集程序检查原始源和目标范围，`read.py` 分别累加长度和计算地址并集。`successor_input` 从解码批次的实际输入读回。`27` 合并查找、分支与分数三项。
- 设备实验对固定的合成编号做前向，第二行总是接着编号 6602 计算。公开记录包含原始分数的摘要。完整词表文件由本机重新采集时写出。

## 第 28–30 章，从语法状态到后继请求

[阅读程序](generation/read.py)只用 Python 3.10 以上标准库。`--detail` 展开每轮各请求的半开区间、候选、目标最大值和交付结果。`--root` 指定另一份同结构记录，默认使用 [results/generation](results/generation)。请保留断言。

```bash
python3 generation/read.py 28
python3 generation/read.py 29
python3 generation/read.py 30 --detail
python3 generation/read.py all
```

| 记录（文件名去掉 .json） | 可以改变的条件与读法 |
|---|---|
| `lexicon`、`mixed` | 同一正则的不同切分。先看后端允许哪些编号，再找混批中这些掩码实际修改的行。单独调用匹配器时只指定一个 EOS，整机还会使用模型配置中的其他停止编号。 |
| `plain`、`sync`、`async` | 同一请求在三组中使用相同的提示与正则。先关闭投机，再对照同步裁剪和异步占位。输出数字 0–9 对应编号 15–24。 |
| `branch`、`open` | 放宽第二位或整个后缀。查看 C 的第二轮与整组的最后一次执行。 |
| `cities`、`direct`、`forced`、`histories` | 同一段英文的两项草稿与逐词对照。只限定文本可能改变切分，另把仅末尾编号不同的两段完整提示放进同一批。原始概率和总变差在语法掩码前计算。 |
| `confidence` | 将 `async` 的接受长度与给定的分数配对。检查各位置参与校准的样本数、残差和与预测。 |
| `learned` | 两套 Qwen3 权重运行六批。按 `slots` 对齐生产、写入和验证时的分数摘要。对照第二批正确与交换两行的内核复算，核查后继模型输入和最终交付。 |
| `shift`、`kernels` | 两种草稿输入构造与验证预算、拒绝采样内核。受控调用，不需要草稿模型权重。 |
| `limit`、`repeat`、`stop`、`conflict` | 对照 `async` 与 `limit`、`repeat` 与 `stop`。`conflict` 有意构造空掩码，A 以 error 结束是预期现象。 |

`steps` 按调度先后编号，其中的 `plan`、`before` 和 `publish.state` 分别在安排之后、确认之前、调用页管理器时取得。`events` 按主机调用的实际先后排列，第一批编号为 1，对应 `steps[0]`。`forward` 在准备注意力输入时记录，`sample` 在采样后的设备状态更新入口记录。`confirm` 是确认函数返回点。它们没有对 GPU 完成时间打点。

`mask.allowed` 展开打包的位集合。`*` 代表所有位都为 1，空列表代表没有合法编号。只处理当前设备 `cu` 边界内的行，未使用的槽可能保留旧值。`device.names` 是执行顺序，`slots` 是请求状态槽。`raw` 先于停止截断，`sent` 是核心交付，`return` 是离线调用的 DELTA 输出。`probe` 的命中另由 `lookup` 记录。页表只留到最后一个实际输入所在页。`device.support` 从掩码后仍为有限值的列还原，`intact` 表示屏蔽列变为负无穷，其他列保持原值。这些短请求没有中途重映射或同时共享的前缀。核对程序将每次物理页分配与该请求的后续读写、发布、释放和探测命中对齐。真正允许迁移或共享时，需另查新映射和读写权限。

`kernels.samples` 的最后一组保持接受率，改变拒绝后唯一可能的输出。`buffers` 给出两份或三份缓冲时的主机与设备读数，第六轮换请求。它们分别检验内核的分布和管理器的可见性。`learned` 的两模型运行另取同步、固定预算和随机采样。公开的摘要可以核对一整行是否相同，不能恢复未公开的词表分数。`checks` 中第一个提议的 `other_qx` 取自另一条请求在同一编号上的概率。`python3 generation/read.py 29 --detail` 用它复算错行后的直接接受概率质量。实际提议仍服从原来的 `qx`。分配过量与两次输出不同是这份记录提供的反例，传入 `--root` 读重采目录时不要求它们必然重现。

`produced` 与 `saved` 包含起草器实际投影和缓存的全部 19 行，`width` 只计可用提议，末批为 0。`read` 是下一批验证前取到的 16 行，`checks` 只记录从首项到首次拒绝为止的 12 项概率检验。

## 第 31–32 章，复查引擎修改与服务回归

```bash
python3 regression/read.py 31
python3 regression/read.py 32
```

[核对程序](./regression/read.py)只需要 Python 3.10+ 标准库。进入 [results/regression](./results/regression/) 阅读记录。SE、AE、SG、AG 分别对应同步即时、异步即时、同步编译、异步编译。Guard 从 AG 仅改分派。数值、编号、页号和实际批序是这次回归的预期。另一个模型或环境生成的新记录应单独分析，避免覆盖留存基线。

- `dispatch.json` 为两次历史提交与固定版的分派比较。每行依次为请求数、总行数、等长条件、模式、规格行数、规格请求数。前两份用当时的候选构造和选择函数，固定配置，只跑 Python 逻辑。读者程序另用容量列推导本例预期。
- `se.json` 等五份按 `number` 对齐计划、分派、设备输入和确认。`step.out` 列为外部名、增量编号、结束标记和命中数。`device.slots` 是请求槽，`writes` 是 KV 槽。`compare.json` 中 `A@16` 指位置 16 的输入所产生的下一项分数。只公开对全词表和整页归约后的统计，重新计算这些统计需要本地采集。
- `time`、`paired` 和 `load` 使用无跟踪条件。`timeline` 另取带 Profiler 的一次跟踪，单位微秒。`pressure` 为分配与调度事件，`snapshot` 为分配器快照统计，`resumed` 单独记录抢占后的命中。`probe-ag` 与 `pressure-guard-total-partial` 是另外两次分派跟踪，`probe-scores` 为第 54 批的整行分数比较。`diverge` 在相同前缀重放时保留最大的五个原始分数。
- `edge-71`、`edge-83`、`edge-97` 来自三个独立进程，后缀是顺序随机种子。先看 `paths` 证实执行规格，再复算每次启动内的配对差、四分位数和两个先后次序。每组报告 24 对，不将同进程的 24 次重复当作 24 次启动。
- `stream`、`repeat` 是两轮实际计时。`frames` 包含相对发起时刻的纳秒数、编号列表、文本和结束原因。`delay_ns` 为相对预定到达的偏移。`audit` 与 `routes` 是开启核心记录的独立运行，避免用它们测服务时延。

## 第 33–37 章，从文件格式到运行中的模型

```bash
python3 extensions/read.py 33
python3 extensions/read.py 34
python3 extensions/read.py 35
python3 extensions/read.py 36
python3 extensions/read.py 37
```

Python 3.10 以上，使用标准库，`all` 连读本专题。保持断言开启。结果在 `results/extensions`，按采集顺序读比按文件名查更方便。

- 33　`prepare` 与 `transfer` 给文件条目、字节和单层复制。`hf` 是独立 CPU 参照的输入与设置。`native、packed、wrong` 各有对 CPU 和对相同设备原生模型的 33 处误差，`missing` 留下缺片诊断。`rel` 的分母用参照张量二范数，`peak` 在误差表中是最大绝对差，在顶层是就绪时查询到的设备分配峰值。文件不含中间层张量。`variant` 的 `tie` 在运行后读取建模配置的标记和两份权重是否同址，`steps` 逐步对照变体增量执行、完整前向与两种 CPU 参照。
- 34　`embed、mean、score` 中 `frames` 按前向次序保存真实词元、起点、末行、完成标记。`uid` 按首次进入执行批的顺序分配。`split.index` 从输入文本恢复原始次序。`values` 保留混批接口返回的全部向量或分数。`solo` 是每条与独算的最大分量差。两种向量模型的 `independent` 另存各次独算的词元与完整向量，用来独立核对请求顺序。额外的长文本只在 `embed` 里。
- 35　`vision` 中的 `plans` 是调度器实际检查编码预算的记录，`chunks` 是执行端各段，`axes` 只保留观测位置。`pre` 记录预处理查询和命中增量。`enc` 记录真实视觉计算和分段摘要，`lookup` 保留各组前缀查询。`tail` 与 `full_tail` 用同一份输入，`cold_tail` 在相同位置更换了另一个编号。`tv` 是末行分布总变差距离。
- 36　`lora` 与 `lora_graph` 的 `keys、lengths、hit、outputs` 按提交次序。各步的 `slots、head、tokens` 按执行次序。`gpu` 是权重槽，`cpu` 是已注册编号。`match` 逐步对照相同提示与适配器的即时独算 logits，`rounds` 是各行对应的生成轮次，从 0 开始。`other` 在存在对照时故意把基础和 22 的同长度独算参照交换。第二个进程另记真实重放编号。两个进程的请求槽和替换顺序可以不同。`shared` 另外按请求身份和请求内步号匹配两个同用 22 的请求与各自独算结果，检查批内换行。
- 37　`pack4` 记录四位码、零点和步长。`half、marlin、awq` 中，`empty、filled、processed、ready` 各为当前与峰值分配字节。装载阶段从 `empty` 重置，后面预热会重新计数。`timing` 给独立层的每次平均微秒与另采的设备符号，`requests_ms` 给完整单请求的计时样本。`marlin.bad` 是组长不合法时的建层错误。`basis_marlin、basis_awq` 各自用 1024 个基向量检查第一层融合投影，保留完整比较的误差、跨界样例和向下投影的分组检查。

复算程序针对留存配置，独立计算分段、归属、内积、码值与资源量，并交叉检查实测事件。它可以发现记录间的不一致。需要改变模型、重建隐藏状态、检验实际层调用时，请重新采集。

## 在本机重新采集（可选）

真实记录来自单张 RTX 4060 Laptop GPU，WSL2，Python 3.12，BF16，V1、Model Runner V2。前四个专题采用 eager，第五个专题改用 Inductor 与分段、整段设备图。上游使用 [vLLM 0.36.0](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94)。前五个专题、第七与第八个专题的模型是 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)。包内不带权重、CUDA 和第三方库。建议新建环境，避免改变其他课程的 PyTorch 版本。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install vllm==0.36.0 torch==2.14.0 triton==3.8.0 \
    transformers==5.27.1 tokenizers==0.23.3 flashinfer-python==0.7.6.post1 \
    httpx==0.29.0 fastapi==0.136.3 starlette==1.11.2 uvicorn==0.58.0
python -c "import torch,vllm; print(torch.__version__,torch.version.cuda,vllm.__version__,torch.cuda.is_available())"
nvcc --version
```

这组记录的 PyTorch 为 `2.14.0+cu130`，使用 CUDA 13.0 的编译工具。先确认本机驱动、平台和 wheel 匹配。FlashInfer 可能即时编译。若系统优先选中了旧版 `nvcc`，检查 `CUDA_HOME`、`PATH` 与链接库路径。实测用 `nvidia-cuda-nvcc==13.0.88`，WSL 的驱动库在 `/usr/lib/wsl/lib`。已有匹配工具链时不用重复安装。若仅在虚拟环境安装 CUDA 13 拆分包，可在激活后这样指定位置，保留已有搜索路径。

```bash
python -m pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-cuda-cccl==13.0.85
export CUDA_HOME="$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$VIRTUAL_ENV/cuda-link"
ln -sfn "$CUDA_HOME/lib/libcudart.so.13" "$VIRTUAL_ENV/cuda-link/libcudart.so"
export LIBRARY_PATH="$VIRTUAL_ENV/cuda-link:$CUDA_HOME/lib:/usr/lib/wsl/lib:$LIBRARY_PATH"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/cuda-link:$CUDA_HOME/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
nvcc --version
```

只采集第 26–27 章时，跳过下面的 Qwen3-1.7B 下载，按第 26–27 章采集说明准备 Qwen3.5-2B。已有同一版模型时，直接将 `MODEL` 指向本地目录。需要下载时运行以下命令。

```bash
MODEL="$HOME/models/Qwen3-1.7B"
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
    --local-dir "$MODEL" --include config.json generation_config.json 'model*.safetensors' \
    model.safetensors.index.json tokenizer.json tokenizer_config.json
```

### 第 1–4 章的采集

先运行 [普通离线调用](entry/first.py)。再选需要的模式，逐个启动独立进程。每次运行新建 `runs/模式名`，已有目录会保留并报错。另选 `--out runs2` 即可重做。

```bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
VLLM_ENABLE_V1_MULTIPROCESSING=0 python entry/first.py "$MODEL"
python entry/capture.py single "$MODEL"
python read.py 1 --root runs
for tag in budget local-sync mp-sync local-auto mp-auto rows stream context
do
    python entry/capture.py "$tag" "$MODEL" || break
done
python read.py all --root runs
```

[采集入口](entry/capture.py)检查发行版和输入。在运行进程内，[观察代码](entry/probe.py)临时包装这个版本的若干内部方法。多进程模式使用 spawn，子进程重新导入入口时也安装核心观察点。它们不写入上游安装目录。`budget` 假定这份模型的层数和缓存布局，并依赖可扩展缓存路径。若平台没有进入此分支，先核对运行日志与生效配置，不能用其他设备的页面数替代本地测量。

[异步实验](entry/streaming.py)还会在 `127.0.0.1` 的临时端口启动一次本机 HTTP 服务，完成后关闭。使用 vLLM 自带的应用和路由，由脚本控制客户读到首项后退出。若客户关闭之前服务已算完，或发送与监听走了另一条分支，就可能看不到预期的撤销。先查 `stream/front.txt`，不应人为补事件。需要复查网络中断时可以在脚本中调整第一次请求的生成长度，注意提示加输出不能超过 192。

离线采集支持 `--prompts 新文件.json`，格式见 [prompts.json](entry/prompts.json)。独立实践用 `python entry/capture.py practice "$MODEL"` 单独采集，可修改 `entry/practice.json` 的提示和停止条件。`close_after` 计数客户端读到的非空文本片段。只用合成输入，记录里会保存完整词元和输出文字。换输入后，首先检查这份记录本身能否解释输入、输出与状态变化。不要要求随机后缀、响应分片、设备容量或批次次序与留存记录相同。

### 第 5–9 章的采集

沿用上面的环境和本地模型。每个样本各自启动引擎。可以先采一份 `pressure`，不必重跑前一专题。默认在 `runs/schedule` 写入同名文件，拒绝覆盖。要换目录，采集时用 `--out`，读回时用 `--root`。

```bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python schedule/capture.py pressure "$MODEL"
python schedule/read.py 9 --case pressure --detail --root runs/schedule
```

其余正文样本可分别选取。每项都要重新装载权重。下列两组跑完后，连同已有的 `pressure` 就可整组读回。

```bash
for tag in chunk wide share together scores fifo window arrival protect cold extra margin late equal strict loose
do
    python schedule/capture.py "$tag" "$MODEL" || break
done
for n in 1 4 7
do
    python schedule/capture.py sweep "$MODEL" --pages "$n" || break
done
python schedule/read.py all --root runs/schedule
```

[采集入口](schedule/capture.py)生成指定词元，直接使用本地同步引擎，固定贪心、忽略 EOS。实际池大小见 `init`。若改变预算，要保证单条请求的最大上下文能装入池内。[观察代码](schedule/observe.py)只在这个进程里插入观察点，会拷回设备数据并做额外的词表运算，不能用日志间隔比较性能。记录包含完整输入与输出，只用合成数据。

实践另运行 `python schedule/capture.py investigate "$MODEL"`。改变条件时先复制 [exercise.json](schedule/exercise.json)，例如用 `--exercise my.json --out runs/variant` 采集第二份。按到达次序排列，名字唯一，输入和输出总长不超过 192，最后一条到达前保持引擎还有工作。若某一轮不再推进，程序至多运行 64 轮后会报错，保留未完成的记录供定位。

### 第 10–15 章的采集

使用上面的同一套环境和模型。完整保留 `entry` 与 `schedule`，本专题复用其中的请求和驱动。先试一组，再按研究问题选择。每条 GPU 命令新建一个引擎，串行执行。程序拒绝覆盖已有文件。中断后改用新的 `--out` 目录。

```bash
python runner/capture.py pressure "$MODEL"
python runner/read.py 10 --case pressure --root runs/runner
```

上面两条命令就可以核对自己刚采集的 Q。对照随书实验时用 `python runner/read.py 10 --case pressure`。如果要复查本专题全部实验，继续采集其余记录。

```bash
for tag in chunk layer together flashinfer raw processed neighbors scores
do
    python runner/capture.py "$tag" "$MODEL" || break
done
python runner/classify.py > runs/runner/classify.log
grep '^{' runs/runner/classify.log > runs/runner/classify.txt
python runner/read.py all --root runs/runner
```

[classify.py](runner/classify.py) 需安装对应 vLLM、Torch、NumPy 和 FlashInfer。用 CPU 张量调用分类逻辑，没有实际启动推理服务。GPU 实验还需按上文准备工具链。两种注意力后端的 [backend.py](runner/backend.py) 使用 Torch Profiler，设备活动依赖可用的 CUPTI。无法采集时以实际结果为准，缺失活动不能推断没有执行。不同设备若自动选中其他后端，先检查实际类型与元数据字段。采集针对本版这两套实现，不保证可直接套用到其他模型或后端。

[compare.py](runner/compare.py)会另算线性层和词表投影，并保存部分中间张量。与 [layer.py](runner/layer.py) 一样需要额外主机和设备内存。换 GPU、精度、工具链或后端，首个差异位置、具体数值与首选编号均可能变化。只在自己的合成输入上运行，记录会包含完整编号。

单独采集实践用 `python runner/capture.py exercise "$MODEL"`。

### 第 16–19 章的采集

沿用上面的环境和本地 `MODEL`，保留 `entry`、`schedule` 目录。使用没有线上请求的独立环境，每次仅启动一个引擎。以下第一组只跑一条。

```bash
python overlap/capture.py duo "$MODEL"
python overlap/read.py 16 --case duo --detail --root runs/overlap
```

按需采集其余各组，或只用包内记录。采集拒绝覆盖旧文件。若中断，改用新的 `--out` 目录，读回时用相同的 `--root`。边界程序直接调用 vLLM Python 实现，需同版依赖，无需启动推理。仅保留最后一行 JSON。

```bash
for tag in serial pair deep pace chunk limit early grammar alternate pressure enough reset cancel reuse
do
    python overlap/capture.py "$tag" "$MODEL" || break
done
python overlap/boundaries.py > runs/overlap/boundaries.log &&
    tail -n 1 runs/overlap/boundaries.log > runs/overlap/boundaries.txt
```

[故障实验](overlap/failure.py)只在自己新建的核心子进程里临时替换 Worker 方法，预期看到带有 `intentional failure in local vLLM lab` 的异常栈。不要把脚本导入共享服务。父程序观察错误传播、尝试在失效实例再提交一次、等待子进程退出，最后关闭客户端。下一条命令单独启动干净的进程。两条命令都用本地固定模型。若没有上面其他组的记录，可分别读 `--case failure` 与 `--case restart`。

```bash
python overlap/failure.py "$MODEL"
python overlap/failure.py "$MODEL" --restart
python overlap/read.py 19 --root runs/overlap
python overlap/read.py all --root runs/overlap
```

设备快照、事件查询与局部控制等待都改变时序，不能用这些记录计算吞吐和延迟。实验按本机单卡 v0.36.0 的配置核对。跨进程到达次序、语法准备轮数、事件查询结果和进程退出时刻都可能不同。读回断言依赖指定分支确实发生。例如 `early` 预期首项是 6602，`reuse` 预期原槽和逆序九页确实重用，`failure` 预期走终止帧分支。若没有观察到这些条件，先检查本地记录，不应把分支差异直接判作引擎缺陷。故障组会留存子进程号与合成请求编号，只使用自有的实验输入。

### 第 20–25 章的单卡编译对照

沿用上面的 vLLM 0.36.0、CUDA、模型和 Python 环境。每条命令启动独立进程。仅使用自己的本地权重和自己生成的可信缓存，结果保存在新的目录，重复实验另取目录。建议准备几 GB 工作空间。不要并行启动这些引擎。首次可能需编译设备代码。单进程、关闭异步调度，目的是隔离主干变化。单项复现可以按前表选组，也可以另开目录执行后面的完整采集。

#### 只复现一个问题

例如只研究 `reshape` 中的 `-1`。下面两个进程各用独立缓存，汇总需要 NumPy，读回只用标准库。

```bash
RUN=$(mktemp -d)
for mode in on heads; do
  python compile/run.py "$mode" "$MODEL" --root "$RUN/runs" || break
done
python compile/report.py --root "$RUN/runs" --case fusion
python3 compile/read.py --root "$RUN/runs" --case fusion
```

切换问题时，按前表同时改采集顺序和两处 `--case`。`history` 需先在同一根目录跑一次 `cold` 来创建编译缓存，再跑 `copy foreign`。汇总只读取后两组。`cross` 需要前两组各自产生的历史，已有 `fusion` 记录时只需再跑 `cross-on cross-heads`。`warm` 复用 `cold` 的缓存。每个模式只采一次，重复实验用新目录。

`report.py --case` 只读指定组的 `run.json` 和 BF16 文件，输出 `$RUN/runs/summary/问题名.json`。其中 `baseline` 为所选组的第一项，`within` 仍是组内对照。它不需要编译缓存、跟踪文件或其他组。`read.py --case` 带 `--root` 时只读该目录中的单项汇总，缺失会报错。要数实际融合内核的启动次数，另采 `trace-on` 和 `trace-heads` 的设备记录。仅凭 Pass 匹配次数无法推断。

#### 采集完整的分章对照

另用一个新目录，从 `cold` 和 `warm` 开始。

```bash
RUN=$(mktemp -d)
mkdir "$RUN/logs"
export VLLM_LOGGING_LEVEL=DEBUG
for mode in cold warm; do
  python compile/run.py "$mode" "$MODEL" --root "$RUN/runs" >"$RUN/logs/$mode.log" 2>&1 || break
done
cat "$RUN/runs/warm/run.json"
```

若要单独观察同一进程中的编译复用，另运行 `python compile/reuse.py "$MODEL" --root "$RUN/reuse"`。它在单独的空目录重新构建显式头数的程序，结果保存在 `$RUN/reuse/reuse.json`。不要与 `runs` 混用。

以下可分开进行。`copy/foreign` 只对实验里的合成请求做内容替换。`heads` 只在当前进程改写已核对结构的两种 reshape。`on` 和 `heads` 必须各用自己的缓存，两个 cross 组等它们都完成后再跑。`bad` 故意传不存在的配置项，记录预期错误。`strict64/strict128` 分别沿用 cold 与 wide 的产物，在运行前限制 BF16 低精度归约。`layers.py` 会覆盖部分注意力结果用于定位差异，不能用于服务。

```bash
for mode in exact small wide cut overload on heads cross-on cross-heads copy foreign strict64 strict128 bad; do
  python compile/run.py "$mode" "$MODEL" --root "$RUN/runs" >"$RUN/logs/$mode.log" 2>&1 || break
done
for mode in cold wide; do
  python compile/layers.py "$mode" "$MODEL" --root "$RUN/runs" || break
done
python compile/projection.py "$MODEL" --root "$RUN/runs"
python compile/output.py "$MODEL" --root "$RUN/runs"
export VLLM_LOGGING_LEVEL=INFO
for mode in trace trace-exact trace-on trace-heads; do
  python compile/run.py "$mode" "$MODEL" --root "$RUN/runs" || break
done
python compile/report.py --root "$RUN/runs"
```

四组 trace 使用 torch.profiler，需要 CUDA 活动跟踪可用。先预热、计时，再另行采集。不带 `--case` 的 `report.py` 需要上面所有正常完成的 run 组和四份 trace，读取本版特定的序列化字段和 BF16 原始文件，写入 `$RUN/runs/summary`。不必把本机结果拷回随书目录。BF16 单个元素两字节，小端。分数每行 151936 项，前缀页为 28 × 8 × 16 × 256。页布局、分段、匹配机会及选中编号均可能随环境改变。脚本对本例的固定条件有断言，若失败先保存日志、比对版本、模型和后端。

另外两组实验独立运行。`boundaries.py` 调用 PyTorch 与本版本分派和校验函数。`upstream.py` 需要可信的[同版源码与测试](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests)和 pytest，先设置 `VLLM_SOURCE` 为源码根目录。不要在该目录内运行，以免遮住已安装的包。DeepSeek-V4.1 使用上游模型状态测试中的替身，不需要其权重。

```bash
python compile/boundaries.py
python -m pip install pytest
python compile/upstream.py "$VLLM_SOURCE" "$MODEL" --root "$RUN/runs"
```

### 第 26–27 章的混合缓存实验

沿用上面的 vLLM 0.36.0 环境，准备一个新目录，保留脚本里的断言。前三个程序用真实的管理器、查找算法和规划器操作构造的元数据，无需模型权重和设备前向。它们仍需安装上面的依赖。

```bash
RUN35="$(mktemp -d)"
export OMP_NUM_THREADS=1 VLLM_DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
python -B hybrid/plans.py "$RUN35"
python -B hybrid/lookup.py "$RUN35"
python -B hybrid/partial.py "$RUN35"
python -B hybrid/read.py lookup --root "$RUN35"
```

设备部分采用 [Qwen3.5-2B 的固定版本](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)。只运行语言模型，单进程、单卡、同步调度、eager、前缀匹配单位 64，使用 240 MiB 页池。页池只占用模型所需显存的一部分。模型权重、激活、设备工作区仍须单独留出空间。采集会临时拦截内部函数、移除缓存索引并改写实验请求的私有副本，每次在独立新进程中执行，限于离线实验。

```bash
MODEL35="$HOME/models/Qwen3.5-2B"
HF_HUB_OFFLINE=0 hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc     --local-dir "$MODEL35" --include config.json 'model*.safetensors'     model.safetensors.index.json tokenizer.json tokenizer_config.json
python -B hybrid/record.py "$MODEL35" on "$RUN35"
python -B hybrid/record.py "$MODEL35" off "$RUN35"
python -B hybrid/lineage.py "$MODEL35" "$RUN35"
python -B hybrid/scores.py "$RUN35"
python -B hybrid/read.py all --root "$RUN35"
```

已有权重时跳过下载。`on` 与 `off` 分别开启和关闭共享分支检查点，`lineage` 独立对照层状态。三个目录里的 `events.json` 记录事件，`.f32` 文件保留输出受限前的分数，`scores.py` 借助 NumPy 重算并列第一、差异项数与总变差距离。采集拒绝复用同名输出目录，以免混入旧数据。程序按本版的层序、页布局和调用路径设计。硬件或后端变化时，先检查实际分组、状态尺寸、分段和写入位置，再比较分数。插桩包含设备同步，不要用来估算延迟。

### 第 28–30 章的语法和投机验证

使用前述 Qwen3-1.7B 的固定快照，重新确认 `MODEL` 指向它。双模型对照另备 [Qwen3-0.6B 快照](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，设 `DRAFT` 指向包含配置、分词器和 safetensors 的目录。留存的双模型结果无需安装或下载模型。采集环境中 XGrammar 为 0.2.9。每种引擎条件各启一个新进程，使用同一进程内的 V1 引擎和单卡 Model Runner V2。设置可写的全新目录，不覆盖既有记录。

```bash
out=runs/generation
python3 generation/lexicon.py "$MODEL" --out "$out"
for trial in mixed plain sync async branch open cities direct forced histories limit repeat stop conflict
do
    python3 generation/capture.py "$trial" "$MODEL" --out "$out" || break
done
python3 generation/shift.py --root "$out" --out "$out"
python3 generation/confidence.py --root "$out" --out "$out"
python3 generation/verify_gpu.py --out "$out"
# DRAFT 指向另备的 Qwen3-0.6B 本地目录。只跑贪心组时可跳过此行，用 read.py 28 或 30。
python3 generation/learned.py "$MODEL" "$DRAFT" --out "$out"
python3 generation/read.py all --root "$out"
```

[词表实验](generation/lexicon.py)复用 vLLM 的正则后端和本地分词器，单独构造必要的配置字段。[引擎采集](generation/capture.py)只在当前进程装观测函数。等首组语法编译结束后一起驱动引擎，避免线程完成顺序改变同批成员。开启投机的组采用 `ngram_gpu`，匹配长度 2–3，最多提议两项。各组均为 BF16、温度 0、eager、启用前缀缓存，每页 16 项。观测改变开销，不能用这份记录测延迟。

[输入构造](generation/shift.py)复用 `async` 和 `cities` 第二批，单独调用两个输入内核，−7 是实验设置的缓冲区初值。[在线估计器](generation/confidence.py)复用 `async` 的接受和作废数，将构造的两列分数与它们配对。固定输入调用 100 次以触发一次拟合。两者都没有运行训练过的草稿模型。

[预算与采样](generation/verify_gpu.py)直接调用 vLLM 的选量方法与 GPU 内核，代价曲线、置信度和采样分布由实验给定。TP 广播由单进程恒等函数代替。统计实验固定提议比例，按各单元格理论概率核查不可能事件和频数偏差。它没有验证真实草稿网络的概率校准。

[双模型采集](generation/learned.py)采用同步调度、eager、BF16、96 MiB KV、两步独立草稿和温度 1 的随机采样。两套权重使用相同的 `tokenizer.json`。可追加 `--tensors` 留下每批输入验证器和起草缓存的分数文件。第二批的 `controls` 用分数副本按原样和错序重放，不会改变引擎的返回。模型状态和采样的观测会增加显存占用及同步，不适合性能比较。

检查器面向随附的单卡短请求与内核实验。更换词表、输入或验证规则后需相应调整检查假设。不同设备上分数、切分路径或实际分批可能有差别。先查首次分歧，不要用手改记录的办法消掉差异。

### 第 31–32 章的单卡引擎改动与本地服务

沿用上方 Qwen3-1.7B 的 `MODEL` 和 vLLM 0.36.0 环境。在 `examples/vllm` 执行。不要从源码树内导入未构建的 vLLM。各进程顺序运行。默认写到 `runs/regression`，结果目录存在会拒绝覆盖。也可以在每条采集命令末尾加 `--root` 指到同一新目录，共用编译缓存。保留空目录给第一次启动。关闭环境中强制指定老 Runner、注意力后端或覆盖显存分配方式的实验设置。设备空闲、构建、驱动和平台会影响结果。本机为单张 8 GiB 显卡、FLASH_ATTN 后端。

```bash
export PYTHONPATH="$PWD/regression${PYTHONPATH:+:$PYTHONPATH}"
python regression/boundaries.py
for m in se ae sg ag guard; do
  python regression/run.py observe "$m" fixed "$MODEL"
done
python regression/compare.py > runs/regression/compare.json
```

`boundaries.py` 调用真实描述符和本章的纯选择函数。观测生成本地 BF16 文件，`compare.py` 需要 NumPy。可另取同版本上游源码，设置 `VLLM_SOURCE` 指向包含 `tests` 的源码根目录，从已装 wheel 的环境运行选择测试。测试文件依赖 pytest。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --noconftest -p no:cacheprovider --import-mode=importlib -q \
  "$VLLM_SOURCE/tests/v1/cudagraph/test_cudagraph_manager.py" \
  -k "test_decode_graph_must_hold_every_request or test_mixed_batch_never_selects_a_uniform_decode_graph or test_varlen_decode_graph_takes_bounded_decode_batches_only or test_uniform_decode_pads_up_to_full_graph or test_uniform_decode_beyond_capture_ladder_falls_back"
```

按问题选做下列对照。`paired` 在同一管理器上切换原分派和新分派。`timeline` 需要设备跟踪可用，原始 `pair.json` 留在本机。`python regression/timeline.py 跟踪文件` 可重新生成时间区间。测空缓存启动时，另取新 `--root` 及新的 `TRITON_CACHE_DIR`、`CUDA_CACHE_PATH`，再用相同缓存路径、不同的输出目录名重启一次。可以只把两次根目录下的 `cache` 指向同一个专用目录。

```bash
for m in se ae sg ag guard; do
  python regression/run.py time "$m" fixed "$MODEL"
done
python regression/run.py paired guard fixed "$MODEL"
for seed in 71 83 97; do
  python regression/edge.py "$seed" "$MODEL"
done
for m in se ae ag guard; do
  python regression/run.py timeline "$m" fixed "$MODEL"
done
for m in ae ag guard; do
  for b in fixed total; do
    python regression/run.py pressure "$m" "$b" "$MODEL"
    python regression/run.py load "$m" "$b" "$MODEL"
  done
  python regression/diverge.py "$m" "$MODEL"
done
for task in pressure load; do
  python regression/run.py "$task" ag total "$MODEL" --partial
done
for m in ae ag; do python regression/snapshot.py "$m" "$MODEL"; done
```

为确认长请求中真的触发了修改，保持分块准入设置，补跑 Guard。两组 `pressure` 会在策略可能生效的批次保存分数。只有相同逻辑输入和调度历史才适合逐项比较。复核命中和运行条件后，再把两个本地结果目录交给 `compare.py`。

```bash
for task in pressure load; do
  python regression/run.py "$task" guard total "$MODEL" --partial
done
python regression/compare.py --burst runs/regression/pressure-ag-total-partial runs/regression/pressure-guard-total-partial
```

`fixed` 给 KV 512 MiB，`total` 不设 KV 字节数，按总显存的 0.47 规划。观察实际页数。若更换设备，需要重新选总预算或请求规模才能接近准入边界。若不能启动，保留失败记录，先核对初始化时的空闲与预热后实测，再另立条件。`--partial` 关闭整段准入检查。复查命中时可从新的根目录另跑这一项 `pressure`，读 `resumed_lookup`。

服务只在本机 `127.0.0.1` 随机端口运行。`audit` 收到第一段后主动断开，并发起同名重试。`resets` 记录预热后和参考请求前两次清空前缀索引的应答，任何一次失败均中止。另用 `requests[].usage` 的命中数和 `core` 中该内部身份的首次执行行数交叉核对。前缀索引清空不会卸载模型或清除编译缓存。`routes` 跟踪正常到达时的合批。`stream` 不安装这些记录。反转顺序再测一轮时选另一输出目录。各轮都是新的进程。

```bash
for m in ag guard; do
  python regression/service.py audit "$m" "$MODEL"
  python regression/service.py routes "$m" "$MODEL"
done
for m in guard ag; do python regression/service.py stream "$m" "$MODEL"; done
for m in ag guard; do
  python regression/service.py stream "$m" "$MODEL" --root runs/repeat
  python regression/read.py 32 --stream "runs/repeat/stream-$m/run.json"
done
```

可以用 `python3 regression/arrivals.py --seed "$SEED" > my-plan.json` 在策略定型后生成一份新的合成负载。`SEED` 自选一个没有使用过的整数，保留实际生成的文件供各条件共用。生成器默认八组，每组包括同源的两条提示、一条独立短提示和一条跨预填充分块的长提示。是否出现命中、具体怎样合批还要看执行记录。

`stream` 或 `routes` 可加 `--plan my-plan.json`。采用留存记录中 `plan` 的数组结构，`case` 取不重复的简短 ASCII 名称，`kind` 为分组，`at` 为相对预定到达毫秒，`ids` 为有效的合成提示编号，`n` 为生成上限。总长不超过 1024。不要在记录中保存个人数据。`--stream` 仅按本文的示例目标计数，新问题请自行选择准则。

### 第 33–37 章的模型扩展

仍从 `examples/vllm` 运行。使用上方的固定环境，图文输入还需 Pillow 和 NumPy，权重读写用 safetensors。各项独立启动，单卡顺序运行。第 33 章使用 CPU 上的 Transformers 与 GPU BF16 两套实现，第 37 章切换为 FP16 激活。实验在 WSL 的 RTX 4060 Laptop GPU 上完成，未改动 vLLM 安装文件。

准备所选章节的本地模型目录，变量均指向快照内带 `config.json` 的目录。运行时关闭联网取权重，下载可在另一台机器完成。

| 变量 | 固定版本 | 章节 |
|---|---|---|
| `Q6` | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | 33、36、37 |
| `EMB` | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) | 34 |
| `RANK` | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) | 34 |
| `MM` | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 35 |

保留原始的 `model.safetensors`、分词器和配置。嵌入和重排保留池化相关子目录，图文保留 `preprocessor_config.json`。设 `TEMPLATE` 指向 vLLM 源码里的[重排模板](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/examples/pooling/score/template/qwen3_reranker.jinja)。不使用普通聊天模板替代它。

```bash
export PYTHONPATH="$PWD/extensions${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
DATA="$PWD/runs/extensions"
python -B extensions/port.py prepare "$Q6" --root "$DATA"
python -B extensions/copy_rows.py "$Q6" --root "$DATA"
for kind in hf native packed wrong missing; do
    python -B extensions/port.py "$kind" "$Q6" --root "$DATA" || break
done
python -B extensions/variant.py variant "$Q6" --root "$DATA"
python -B extensions/pooling.py embed "$EMB" --root "$DATA"
python -B extensions/pooling.py mean "$EMB" --root "$DATA"
python -B extensions/pooling.py score "$RANK" --template "$TEMPLATE" --root "$DATA"
python -B extensions/vision.py "$MM" --root "$DATA"
python -B extensions/adapters.py lora "$Q6" --root "$DATA"
python -B extensions/adapters.py lora_graph "$Q6" --root "$DATA"
python -B extensions/sharing.py shared "$Q6" --root "$DATA"
for kind in pack4 half marlin awq; do
    python -B extensions/lowbit.py "$kind" "$Q6" --root "$DATA" || break
done
for kind in basis_marlin basis_awq; do
    python -B extensions/basis.py "$kind" --root "$DATA" || break
done
python -B extensions/read.py all --root "$DATA"
```

使用新目录。转换会写出约 1.50 GB 的分组文件和 0.85 GB 的四位文件，另留中间量、三组局部适配器和编译缓存。程序拒绝覆盖已有的记录或转换目录。第 33 章在 `native` 中先保存原生中间量，随后在其他进程读取，不能调换顺序。`missing` 预期拒绝缺片，程序检查原因。第 36 章使用固定种子的测试增量，只修改第一层 Q。先运行 `lora` 留下独算参照 `solo.pt`，再在同一结果目录启动 `lora_graph`。后者在主干重放之后读取词表分数，不在捕获的层内挂钩。

第 37 章的 `pack4` 只做范围量化并写成 AWQ 布局，没有使用校准集。`marlin` 记录本机自动选择，`awq` 在该进程内显式替换方法作控制。真实内核名依赖设备和构建，需要 PyTorch Profiler 能记录 CUDA 活动。各组微秒数和等待时间都保留了原始样本。本程序不要求你的机器得到同样的时间。若版本、模型、前缀策略、调度次序或内核选择不同，先对照各文件的实际记录再解释章内断言。
