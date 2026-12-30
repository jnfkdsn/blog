---
description: 从选择性验证导致的分布偏差，追到在线估计器使用的整行特征、首次拒绝和有效样本数。
keywords: vLLM、自适应验证、OnlineAcceptanceEstimator、选择偏差、接受率校准
updated: 2026-12-30
pageClass: compact-tables
---

# vLLM 如何估计草稿的接受率，哪些位置能用于校准

目标模型的计算最贵。如果一条请求有两项草稿，而另一条请求有十项，引擎未必值得把十二项全部验证。决定投入多少计算之前，它需要预估每个位置**在前面的草稿都被接受的条件下**还有多大机会通过。

[逐项验证的接受公式](./residual.md)需要目标概率。等它算出来再决定要不要验证，开销已经付了。只看草稿模型自己的预测，能不能提前筛掉一些不太有把握的词元？

## 按抽中的词元挑选，会改变输出概率

设草稿模型和目标模型都以 $3/4$ 的概率选择 A，以 $1/4$ 的概率选择 B。两者完全相同，严格按拒绝采样验证，抽到什么都会通过。

现在给引擎加一条看似保守的规则。草稿抽到高概率的 A，就提交验证。抽到低概率的 B，就放弃这次投机，让目标模型独立生成一项。

| 第一项草稿 | 发生概率 | 最终输出 A 的条件概率 |
|---|---:|---:|
| A | 3/4 | 1 |
| B | 1/4 | 3/4 |

两条路径合在一起，A 出现的概率变成了 $3/4+3/16=15/16$。**送到验证器的提议已经全部是 A**，验证器却仍然按原分布计算接受概率。即使它的每一次比较都算对了，也恢复不了目标分布。

一个足够的条件是，给定之前的前缀，是否验证当前位置与这个位置的随机抽取结果无关。比如只看整行分数中最大的概率。此例中无论抽到 A 还是 B，这个值都是 $3/4$。对多步草稿，还要检查后续位置对前面选择的影响。第二行分数已经读过第一项，若再用第二行去决定**要不要验证第一项**，仍有可能泄露第一项的信息。[多步反例](../../inference-systems/speculation/adaptive.md)解释了这种依赖。

## 从整行分数预测通过率

在使用在线估计器的[草稿模型路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/speculator.py#L638-L674)里，代码先选词元，随后调用 `predict`。这两个调用的先后并不决定有没有偏差。关键在于 `predict` 收到的是整行 logits，并没有把刚选出的编号当成特征。

设温度为 1，$u$ 是这一行 softmax 中最大的概率。估计器用它的对数几率作特征。若最大分数位于 $h$，将各分数 $z_i$ 同减 $z_h$，最大项的指数就变成了 1。

$$
\begin{aligned}
S &= \sum_{i\ne h}\exp(z_i-z_h),\\
u &= 1/(1+S),\\
f &= \log\frac{u}{1-u}=-\log S.
\end{aligned}
$$

直接算 $1-u$ 有个问题。分布非常集中时，$u$ 可能已经舍入到 1。[GPU 内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L320-L363)直接累加剩下的指数项，即使最高分并列也只排除其中一个。有效行的特征限制在 $[-40,40]$。若温度为零，[特征计算](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L232-L247)使用未缩放的分数，验证器仍按确定性提议处理。

第 $j$ 项的预测值为 $\hat c_j=\sigma(wf+b_j)$。这里 $\sigma$ 是 sigmoid，所有位置共用斜率 $w$，各自有截距 $b_j$。用[初始系数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L12-L17)代入 $u=3/4$，得到 $f=\log 3$，预测值约为 0.58645。这个数字与 0.75 不同，更没有预测出刚才两模型完全相同时的真实通过率 1。最高概率只反映草稿有多集中，目标模型是否同意，需要从验证结果中学习。

## 六项草稿为什么只有五个标签

回到[三条数字请求](./trial.md)。第二轮每条都有两项草稿。把验证结果写成下表，数字为字符。

| 请求 | 草稿 | 验证器交出的序列 | 第 1 项 | 第 2 项 |
|---|---|---|---|---|
| A | `23` | `234` | 通过 | 通过 |
| B | `28` | `23` | 通过 | 拒绝 |
| C | `93` | `2` | 拒绝 | 未观测 |

C 已经把 `9` 改成了 `2`。原来第二行是在 `19` 后验证 `3`。我们想预测的却是**第一项通过时**第二项继续通过的机会。C 没有满足这个前提。算过第二行，不能给它记一次失败。

[统计内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L44-L75)先从设备选出的数量减去一项，得到通过的草稿数 $a$，最小取零。减掉的可能是修正项，也可能是全通过后的额外输出。再加上被作废的草稿数，得到参加本轮验证的草稿总数。只给其中前 $a$ 项记成功，若还有下一项，给它记失败。特征无效的行也要排除。因此第一项有三次观测、两次成功，第二项只有两次观测、一次成功。把 C 的第二项计入分母会把 $1/2$ 错算成 $1/3$。

[复放程序](../../../../../examples/vllm/generation/confidence.py)从 `async.json` 取出请求槽、设备选出的数量和作废数。为单独检验标签，程序给所有位置配上最高概率同为 $3/4$ 的两列分数，交换 B 行两列的次序，直接调用真实估计器。原来的查表运行没有草稿网络，这些分数是实验输入。

[实测记录](../../../../../examples/vllm/results/generation/confidence.json)中的两列样本数是 3 和 2。还可以从截距更新所用的残差和反推成功数。每个样本贡献“标签减预测值”，第一列合计约 $2-3\times0.58645=0.24065$，第二列约 $1-2\times0.58645=-0.17290$。复用同一组数据走到[第 100 次更新](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L461-L495)，经过一次带正则和阻尼的拟合，两个预测值分别变为 0.65248 与 0.51504。本次所有行的 $f$ 都相同，数据只能告诉我们 $w\log 3+b_j$ 的组合效果，无法单靠这些样本区分斜率和截距的贡献。读者程序把实测系数代回公式复算预测。重复数据只为触发一次更新，不能拿来评价对新请求的预测精度。

这也解释了一个容易忽略的执行顺序。[上轮的验证结果](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/speculator.py#L675-L687)必须在下轮起草覆盖同一请求槽的特征前交给估计器。否则计数依然是 3 和 2，学习时却会用下一轮的分数解释上一轮的成败。

有些模型可以直接提供条件通过率。例如启用自适应验证且有已训练置信头的 [DSpark 路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L168-L175)会关闭这套在线估计器。获得一组预测值后，[预算分配](./budget.md)还需要考虑前几项能否同时通过，以及整个批次增加一行要付出多少代价。
