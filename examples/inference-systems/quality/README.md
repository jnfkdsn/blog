# 推理时计算、答案选择与工具恢复

从[读者工程](../README.md)的 `examples/inference-systems` 目录运行。下列命令只用 Python 3.11 或 3.12 标准库。结果文件保留在 [results/quality](../results/quality/coverage.txt)。不用下载模型也可以从每一位数字的原始分数重新抽出同一份答案。

```sh
python3 quality/coverage.py
python3 quality/search.py
python3 quality/lookahead.py
python3 quality/branches.py
python3 quality/process.py --task 18 --width 3
python3 quality/process.py
python3 quality/sensitivity.py
python3 quality/allocation.py
python3 quality/contrast.py
python3 quality/trace.py
```

## 第 46 章　选择器看得见什么

[采样与判卷](./tasks.py)将提示、数字分布、验算和判卷分开。每次从 15 到 24 这十个编号中抽一个。随机数由两因子、候选序号和位置唯一确定。两种温度使用同一组均匀数。三组题均不相交，每题同一顺序保存八份，单份四个数字。`answer` 保留前导零，`scores` 的每行是给定本路径先前所有数字时的十项原始 logits。

[拟合](../results/quality/fit.json) 256 题、[选参数](../results/quality/dev.json) 128 题、[留出](../results/quality/test.json) 256 题。模型每次直接填空，未启用对话或思考模板。主实验温度 2.5，另有 [1.15 的对照](../results/quality/cool/meta.json)。所有答卷只用整数乘积判分。验算只取模 9，余数相同仍会有错。三种选择器并列取最早一次。`coverage.py` 先验证三个分数档的精确概率，再用两种温度的拟合题回看 44 × 59，用留出题统计重复、pass@k 和投票翻转。最后检索高温选参数组中已覆盖却被验算规则误排的题。[参考输出](../results/quality/coverage.txt)中的 `distinct` 对每题分别去重后求和，`subset_est` 是等概率选子集时平均覆盖的题数，除以 256 才是比例。

## 第 47 章　诊断提议和剪枝

[完整树](../results/quality/tree.json)的键为不含提示的数字前缀，空串对应根。`search.py` 输出正确前缀的质量、排名、被剪掉的第一步和两种终局规则。末尾按所有叶子的真实排名计算独立抽样 1、2、3、4、8、16、32、64 次时的出现率、选中率和追加收益。`expanded` 计读取过的前缀分数行。另在一组[固定解法和工具输入](../results/quality/interventions.json)上按正确路径乘概率。`steps` 的两条路径分别为强制输入 2596 和逐步贪心，切勿把第一条当成自由生成。[参考输出](../results/quality/search.txt)。

`lookahead.py` 先选择要查询的三位前缀，再按路径概率、条件通过率或联合概率排序。[前瞻记录](../results/quality/lookahead.txt)将每一行查询、每一个被检查的终点计入开销，前瞻的结果可以留给终局排序。

`branches.py` 在相同分数上用[教学页池](../engine/pages.py)实际分配物理页、复制尾页和核对所有槽的编号，不运行模型。[页表统计](../results/quality/branches.txt)不代表全 GPU 实现的流量。`serial` 控制每个孩子写完就提交，或全部预留后再一起提交。

[24 点重放](./process.py)只需[设备分数表](../results/quality/cards.json)和[局面与提示](./cards.py)。`--task` 从 1 数，`--k` 限制每个菜单最多提出几项，`--width` 限制每层保留几个局面。先看第 18 题的宽度 1、2、3，再比较第 23、28 题。换成第 1 题，看 `audit` 列出的可赢步骤在完整菜单里排第几。`still solvable at loss` 列出失去最后一条可达路径时，留下的状态中仍有数学解的题。`possible` 穷举所有合法步骤，`reachable` 只沿给定的提议继续，二者都不参与剪枝。每行同时列出路径分数和局面分差，`proposal` 排序不读分差，打印时才显示。无参数时[汇总](../results/quality/process.txt)中的 `cost` 依次计需要的菜单数、估值提示数、两者合计输入词元数。`last only` 只改变最后一层的候选数。

## 第 48 章　改变决定时可用的信息

[分组敏感性](./sensitivity.py)按 `48-模式-序号` 生成固定排列，序号 0–159。开头的 `ceiling` 分别在留出组、选参组用动态规划计算预知未来时能达到的结果，只改变是否允许完美判卷。随后每次重排都保持两种顺序的停止条件一致，按组对照支出。[输出](../results/quality/sensitivity.txt)中的题号、组号都从 1 数。`within` 只打乱组内题序，`regroup` 重分组后恢复组内相对次序，`draws` 只重排每道题已有的候选。

[分配程序](./allocation.py)中的 `offline` 只负责已知曲线的离线规划。`fit` 从拟合题构造单步表，`choose` 在选参数组的六档预算上最大化累计答对数。运行 `python3 quality/allocation.py --dev` 可在读取留出组之前停下。`plan` 产生顺序与停止位置，`measure` 才读真实判定和截止时刻。`--trace` 另列每组在平均三份时的动态分配与交付。早停用的分数为约束下的自然对数概率。`cost` 和 `partial` 的单位均为假设的串行时间，验证过一份要五个单位。`oracle` 预知全部正误，是固定候选顺序下的上界。

[完整表](../results/quality/allocation.txt)按 32 个八题组比较。`paired` 的输入为 32 个组间差值，单独比较固定八次时则用 256 个题间差值。`contrast.py` 用冻结的高温配置作事后对照，[每对数字](../results/quality/contrast.txt)依次为答对数、已用候选数，四列为低温固定、低温动态、高温动态、高温阈值。`same gate` 固定停止条件，逐组核对花费，比较轮流和按增益分配。后面还有换选择器时的改对与改错次数，以及第十组的两种交付约定。

`trace.py` 默认[重放第十组](../results/quality/trace.txt)，输出每份候选、更新后的胜者、胜者的对数概率与验算标记，以及能否继续。`stop` 表示单题停止，整组用完预算时其余题也要交付。组号从 1 起，组内题号从 0 起。重现正文中第 15 组的差别，可以运行下面两条命令。

```sh
python3 quality/trace.py --group 15 --budget 2 --method rotate
python3 quality/trace.py --group 15 --budget 2 --method gain
```

`--method threshold` 使用选出的 −4 门槛，`rotate` 才是对照用的 −2。`--deadline` 可独立改变截止时刻，默认 98。

可以替换 `priority` 或 `pick` 研究新策略。同一候选表只能支持前缀顺序不变的决定。若下一轮会根据反馈重写提示，必须重新生成与新前缀匹配的候选。这里的留出答案和对照都已经公开，自己提出研究结论时应重新留题。

## 第 49 章　工具结果、身份和 KV

使用读者工程的 CPU PyTorch 环境运行以下命令，无需对外发送请求。

```sh
python quality/resume.py
```

[暂停接口](../engine/workflow.py)只在前向完成之后接管一份已提交的页表。每任务一个控制器，调用标识在该控制器的生命期内唯一。等待期间不要另外修改该表。`resume` 接收应用授权决定、缓存共享域和从回执生成完整编号的函数，成功后把新表及其起算位置交给调用者。调度、真实身份认证、持久化和外部补偿不在该接口内。

[恢复程序](./resume.py)只模拟一个预订工具和一条候补查询。输入已固定，`serialize` 按给定格式取已保存的重分词结果。两层模型使用一一映射后的小编号。它会逐层核验 KV、所有新行和下一步，用进程内带去重的模拟工具检查动作次数。[参考输出](../results/quality/resume.txt)中 `pages` 是 B 取消前和取消后占用的物理页，`arrival` 是假设的交付时刻。独立的 Qwen3 恢复记录见 [tool](../results/quality/interventions.json)，它使用连续 KV，按整页截取位置。`matched` 对照相同的 12 项切分，`probe_tv` 比较追加编号 13 后的分布。

## 可选的本地设备采集

使用主工程中与 `measure.py` 相同的 [Qwen3-1.7B 文件清单](../cases/qwen3.txt)和 CUDA 环境。此次为 RTX 4060 Laptop GPU 8 GiB、Python 3.12、PyTorch 2.9.0+cu126、Transformers 5.5.3，BF16 Flash SDPA。下列命令将新记录放在自己的目录中。把 `QWEN` 指向本地权重。每个命令只装载一套模型。

```sh
mkdir -p my-run
python quality/capture_cards.py "$QWEN" my-run/cards.json
python quality/process.py --data my-run/cards.json
python quality/capture.py "$QWEN" my-run/cool 1.15
python quality/capture.py "$QWEN" my-run/wide 2.5
python quality/interventions.py "$QWEN" > my-run/interventions.json
```

[24 点采集](./capture_cards.py)按剩余张数分层，对前四项能到达的所有状态去重，保存提示长度、候选列和对应的单词元分数。只读取每行末个有效位置。一次采集的工作量与单次搜索的开销分开统计。

[采集程序](./capture.py)先核对模型文件，再按每八题、每题八份做增量前向。采集完整树时则按深度每批至多 64 个前缀重算。低温的树使用另留的 47 × 68。高温的树有意选择低温拟合组第一份答错的首题 44 × 59。两棵树不用于比较温度效应。[单独的控制实验](./interventions.py)重算正确路径、贪心路径和工具边界。不同批次、后端、版本可能产生不同分数，先找相同前缀上的第一次变化，再比较最终答案。
