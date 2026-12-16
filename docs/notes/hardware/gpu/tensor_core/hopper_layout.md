---
order: 2
title: Hopper 矩阵描述符与 shared 输入布局
---

# Hopper 矩阵描述符与 shared 输入布局

在 SM80 上，warp 先用 `ldmatrix` 从 shared memory 取 A、B，再把线程寄存器中的片段交给 `mma.sync`。Hopper 把协作范围扩大到四个 warp。一种 WGMMA 形式允许两个输入都留在 shared，四个 warp 共同发起乘加，得到的部分和仍分布在各线程的寄存器里。要用好这条路径，可以先看一块输入能供多少个输出复用，再算这些输出在寄存器里要占多少空间。[SM80 的寄存器片段](./sm80_fragment) · [Hopper 的 WGMMA 操作数](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma)

## 1. 从一个 warp 的乘法到四个 warp 的乘法

取 FP16 输入、FP32 累加，把一乘一加计作 2 FLOP。要算一个 M×N 输出块的 K 项贡献，A 有 M×K 个元素，B 有 K×N 个元素。先只数**一条指令所需的不同输入元素**，每个输入计一次。于是 FLOP 数为 `2MNK`，输入字节数为 `2K(M+N)`。两者相除得到 `MN/(M+N)`。表中的最后一列另外计算结果的寄存器成本。

| 指令形状（FP16 → FP32 累加） | 参与线程 | A + B 输入字节 | 计算量 | FLOP / 逻辑输入字节 | 每线程的 FP32 累加值 |
|---|---:|---:|---:|---:|---:|
| SM80 m16n8k16 | 32 | 512 + 256 | 4,096 | 5.33 | 4 |
| Hopper m64n8k16 | 128 | 2,048 + 256 | 16,384 | 7.11 | 4 |
| Hopper m64n64k16 | 128 | 2,048 + 2,048 | 131,072 | 32 | 32 |
| Hopper m64n256k16 | 128 | 2,048 + 8,192 | 524,288 | 51.2 | 128 |

先从第一行走到第二行。四个 warp 各自拥有 16 行输出，用各自对应的 A 行与**同一组 B 列**做点积。M 扩为四倍，B 仍是 256 B。再保持 M=64，把 N 从 8 增到 64，A 的 2048 B 仍可服务全部输出列。最后一行相当于在同一输出区铺 4×32 个 SM80 的 16×8 小块。把逻辑工作合在一个矩阵指令里，减少了程序需要表达的乘加次数，也给了硬件在指令内部复用输入的机会。SM80 的多条指令同样可以复用寄存器片段；上表算出的 51.2/5.33 约 9.6 倍，衡量的是**单条指令覆盖的逻辑复用**。实际 shared 流量、发射间隔和运行时间各有自己的测量口径。

GH100 的 SM 框图有四个处理分区，各画有一个 warp scheduler、一块 16,384×32 bit（64 KiB）的寄存器文件和一个第四代 Tensor Core。软件侧的 warpgroup 取同一 CTA 中连续四个 warp，首个 warp 的编号是 4 的倍数。框图说明了整个 SM 可用的资源；程序要依赖的是 128 个线程共同执行指令以及每个线程得到的输出坐标。这些公开资料没有给出某个 warp 绑定的物理单元编号、B 在电路里传了几次，也没有给出 NVIDIA 选定 M=64 的唯一原因。[GH100 SM 框图，图 4](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [PTX 的 warpgroup 定义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-warpgroup)

### 输入在 shared 还是在线程寄存器

看表的最后一行。仅一块 D 就有 16,384 个 FP32 值，占 64 KiB，平均每个线程要持有 128 个 32 位寄存器。H100 每线程最多可用 255 个寄存器，地址、循环状态和 epilogue 临时值还要从这份额度中取。选择 **SS**（shared/shared），指令取的是 A、B 的两个描述符，线程省去显式装入和持有两个输入片段的工作，代价是 shared 中的输入槽必须一直有效到异步消费结束。[Hopper 寄存器资源](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#occupancy) · [输入槽的最后一次使用](./wgmma_groups)

若 A 本来就在线程手里，另一种选择是 **RS**（register/shared）。对这里的 FP16 形状，每线程以四个 32 位寄存器装八个 FP16 作为 A，B 仍用 shared 描述符。以 FlashAttention 为例，第一条乘法先算分数 QKᵀ，线程对分数做行归约和 softmax，然后用得到的 P 算 PV。若 P 已在寄存器里，转成所需精度并排成下一条指令的 A 片段，就可以直接发起第二次乘法，省下一次写 shared、交接和再读。寄存器中已有数据只是第一步，还得逐坐标对上持有者与打包次序；FlashAttention-3 的 FP8 路径甚至专门安排了一次寄存器重排。在 N=256 时，D 和一份寄存器 A 合计 128+4=132 个字/线程，单凭这个数字推不出寄存器溢出。类似地，在 W4A16 内核中，即使线程已经把四位权重解包成 FP16，也要先确定它在这条乘法中是 A 还是 B。RS 只有 A 能直接接这些寄存器。[FlashAttention-3 的两次 GEMM 与寄存器布局](https://arxiv.org/html/2407.08608v2#S3.SS3)

## 2. 一块矩阵的两种存法

回到 SS。矩阵单元现在拿到两个描述符，要从 shared 读出具体数值。**对每个 A[m,k]，消费者算出的字节地址必须和生产者写入它的地址一致。** 即使知道 A 的形状和基址，A[9,2] 的偏移仍可能是 276 B，也可能是 148 B。这取决于面板在 shared 里怎样铺。

固定乘法 D[64,8] = A[64,16] × B[16,8]，输入为 FP16，对应一条 `m64n8k16` 指令。只跟踪 A，选择 K-major，即 A 的一小段沿 K 连续。八个 FP16 占 16 B。将八行各取这样的 16 B，组成一个 128 B 的 **core matrix**。在这条 FP16 路径，它形如 8×8。换成 TF32，同样 16 B 只能容纳四个元素，A 的基本块便是 8×4。先按字节理解这块砖，换类型时只需重新计算里面能装几个数。[PTX 各输入类型的 core matrix](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout)

A 一共有八组行、两组 K，共十六块砖。砖内按行存放。把砖铺进 shared 时，可以先放同一行组的左右两块，再换下一组行；也可以先把左边八块放完，再放右边八块。图中每格是**整块砖的起点**，单位为字节。两幅图的逻辑坐标完全相同。

![同一块 64×16 输入的两种砖序。A[9,2] 所在砖在左图从 256 B 开始，在右图从 128 B 开始。](./hopper-core-order.svg)

从左上角出发，向右跨八个 K 的距离叫 **LBO**（leading byte offset），向下跨八行的距离叫 **SBO**（stride byte offset）。这两个定义适用于这里的 K-major、无 swizzle 布局。左图向右一步是 128 B，向下一步是 256 B。右图向右要跳过整个左半矩阵，共 1024 B，向下一步只要 128 B。两种布局都使用 2048 B；矩阵形状和占用量都不足以决定地址。

把这两步写成公式，任意一个 FP16 元素的字节偏移就有了四个来源。

```text
(m // 8) × SBO       走到第几组行
+ (k // 8) × LBO     走到左砖或右砖
+ (m % 8) × 16       走到砖内的哪一行
+ (k % 8) × 2        走到该行内的哪个 FP16
```

A[9,2] 在第二组行的左砖里，砖内偏移为 16 + 4 = 20 B。左图得到 256 + 20 = **276 B**，右图得到 128 + 20 = **148 B**。再看右砖中的 A[14,11]，砖内偏移为 6×16 + 3×2 = 102 B。左图得到 256 + 128 + 102 = **486 B**，右图得到 128 + 1024 + 102 = **1254 B**。若每个行组末尾另留 32 B 空隙，左图只需把 SBO 从 256 改为 288。第零组的位置照旧，第一组整体后移 32 B。编译器可以通过两个步长描述这种放置，无需为十六块砖逐一传地址。

## 3. 从 shared 布局构造描述符

现在令 A 的起始 shared 地址为 `0x1000`，选左图。指令已经规定形状与输入类型，K-major 也由所选操作数形式和转置控制确定。余下要告诉消费者的就是起点、两个步长以及砖的排法。起点和步长按 16 B 对齐，低四位恒为零，三个字段分别以 16 B 为单位编码。尚未使用 swizzle 的这块 A 可以直接手工组装。

| 位 | 字段 | 这块 A 的取值 |
|---|---|---|
| 13…0 | 矩阵起点 | 0x1000 / 16 = 0x100 |
| 29…16 | LBO | 128 / 16 = 8 |
| 45…32 | SBO | 256 / 16 = 16 |
| 51…49 | swizzle 重复模式的 base offset | 0 |
| 63…62 | 布局类型 | 0，无 swizzle |

其余位取零，三个非零字段拼出 **`0x0000001000080100`**。用右图写入时，高低砖的位置都变了，新的描述符应为 `0x0000000800400100`。假如字节按右图写，描述符还指示左图，消费者在 276 B 处会读到右图第三组行左砖的砖内偏移 20，即 **A[17,2]**。所有地址都对齐，访问也在数组范围内，错的是参与乘法的行。单看指针合法性查不出这种错。[PTX 矩阵描述符字段与编码](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor)

## 4. 从八个行首看出为什么要 swizzle

真实 kernel 往往一次搬进较宽的 K 面板，供后续多条指令分段使用。现在把 A 的面板扩到 64 列 FP16，每行 128 B，当前 WGMMA 仍只取前 16 列。此时值得先问一个访存问题。若直接按行写，行 0 到 7 的前 16 B 会落到哪些 shared bank？

在 shared 的 32 个 bank 中，每个 bank 每时钟可提供一个 4 B 字。理想分散的访问合计 128 B，连续地址每过 128 B，bank 编号也正好绕一圈。一块 core matrix 恰有八段 16 B，容量相当于一圈 bank；能否把这八段散开，还要看八个段首落在哪里。这把指令的基本块和布局使用的地址位联系了起来。单条 WGMMA 经历的物理拍数需要另行测量。[CUDA shared memory banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

对这组地址，bank 编号为 `(字节地址 // 4) % 32`。对齐的一个 16 B 段占四个相邻 bank。行 0 的第一段从 bank 0 开始，跨一行 128 B 又回到 bank 0。八个不同的短行全挤在同四个 bank；旁边还有七组 bank 可用。若只改变每行中 16 B 段的位置，就可以散开这些请求，同时保留段内八个 FP16 的连续性。[shared bank 与请求的服务粒度](../microarch/shared_banks)

128 B 模式的一种画法如下。基址先对齐到 1024 B。每行有八个物理槽，逻辑段号为 g，行号为 r，把段写到 `g XOR (r % 8)` 号槽。固定一行，八个段号各占一格，因此写入不会相互覆盖。反过来固定一个逻辑段，八行恰好落在八个不同的槽，也就落在八组不同的 bank。这两个性质解释了 XOR 在这里的用途。对同一个 64×64 FP16 面板，重排前后都占 8192 B。A4 中的 padding 靠增加行距来错开 bank，这里的排列只交换已有槽位。用 TMA 产生支持的 swizzle、用匹配的描述符消费时，kernel 可省去每个元素的软件 XOR；用普通线程写同一布局时，写地址仍由程序计算。

![两个八行段表。蓝格里的 0 表示同一个逻辑段号，重排后它在不同行占据不同物理槽。](../images/wgmma-segments.svg)

指着图中右表第 1 行看，逻辑段 0 去了物理槽 1，原来的物理槽 0 里装的是逻辑段 1。第 9 行重复这个排列。A[9,2] 在逻辑段 0 内偏移 4 B，故其面板内偏移是 9×128 + 1×16 + 4 = **1172 B**。A[14,11] 属于逻辑段 1，第 14 行把它放到 1 XOR 6 = 7 号槽，故偏移为 14×128 + 7×16 + 6 = **1910 B**。这张图能预测 bank 编号的分布。要算一次 WGMMA 的内部请求数或耗时，还需要相应设备的执行证据。

**让读错的段反映到乘积上。** 取 A[m,k] = 16m+k，B 的第 2 列只在 k=2 处为 1，其余全为 0。输出 D[9,2] 应该直接选中 A[9,2] = 146。现在令生产者正确完成 XOR 排列，让一个普通消费者照行主序读行 9 内的第 4 字节。它实际取到 A[9,10] = 154，于是复算的输出变成 **154**。如果把 A 全填成 1，两种读法都会算出 1。这也是调试布局时让输入随坐标变化的理由。

### 32 B、64 B 与 128 B 模式的共同规则

把未重排的字节偏移记作 u。对完整模式边界对齐的 K-major 面板，三种 swizzle 都保留地址的低四位，将从 bit 7 开始的若干位异或进从 bit 4 开始的段号。行宽 W 为 32、64、128 B 时，分别取 1、2、3 位。

```text
段号的改变量 = (u >> 7) & (W / 16 - 1)
重排后偏移   = u XOR (段号的改变量 << 4)
```

这也解释了为什么不能对所有行宽都照抄“段号 XOR 行号”。位 7 每经过 128 B 才翻转。128 B 行宽下每行换一次，64 B 行宽下每两行才换一次。比如 64 B 模式的 A[9,2]，u = 580，(580 >> 7) & 3 = 0，所以物理偏移仍为 580。下面只改变面板的布局，指令消费的 A 均为 64×16，起点均为 0x1000。

| 生产者排法 | LBO / SBO（字节） | 描述符 | A[9,2] | A[14,11] |
|---|---|---|---:|---:|
| 无 swizzle，同行组先放左右砖 | 128 / 256 | `0x0000001000080100` | 276 | 486 |
| 32 B | 16 / 256 | `0xc000001000010100` | 292 | 454 |
| 64 B | 16 / 512 | `0x8000002000010100` | 580 | 934 |
| 128 B | 16 / 1024 | `0x4000004000010100` | 1172 | 1910 |

后三行采用 CUTLASS 的 K-major 规范排法。沿 K 的第二个 16 B 段仍在同一排里，沿 M 到下一组八行才需要 SBO。对这种 K-major swizzle，PTX 在 16 B 归一化坐标下把沿 K 的步长隐含为 1，CUTLASS 在字段里也填 1。第 6 节 Triton 的 A 每条指令只取一行 64 B 中的 32 B，这两个短段的寻址没有用到显式 LBO，所以其字段填 0 也给出相同坐标。手工复现本表可直接填 1。换成 MN-major 或让指令跨出原来的布局单元，应按新布局重新求步长；Triton 源码还为跨单元时取显式步长保留了路径。不能据这两个编码断言所有 swizzle 都忽略此字段。[PTX 的主序、LBO 和 SBO](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout) · [CUTLASS 的 K-major 构造](https://github.com/NVIDIA/cutlass/blob/v4.5.2/include/cute/atom/mma_traits_sm90_gmma.hpp#L240-L268) · [Triton 提取布局步长的条件](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAHelpers.h#L213-L241)


## 5. 矩阵起点与重复模式的起点

上表有一个容易漏掉的前提。128 B 模式每八行重复一次，周期为 1024 B。起点 0x1000 正好落在周期边界，按起点后多少字节做 XOR 即可。描述符还给了三个 base offset 位，供程序说明整套排列从哪个 128 B 位置起算。矩阵起点以 16 B 为单位，base offset 则取自**重复模式起点**的地址位，两者记录的信息不同。

例如将整个 128 B 模式的面板平移到 0x1080，并约定生产者从那里重新开始原来的八行排列。仍取面板开头作为当前矩阵起点。此时起点字段是 `0x1080 >> 4 = 0x108`。重复模式没有从 1024 B 边界开始，按 PTX 规定算出 `(0x1080 >> 7) & 7 = 1`，填在位 51…49。两个步长都保持原值，得到 **`0x4002004000010108`**。只把原描述符低位增加 8，会漏掉这个 1。32 B 和 64 B 模式的完整重复边界分别是 256 B 和 512 B。[PTX 所列的三个模式边界与 base offset 公式](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor)

这三个 bit 可以理解成八行图的一个刻度。0x1080 位于当前 1024 B 周期的 **1 号 128 B 槽**，软件生产者却把它当作图中的第 0 行。按这种摆法还原坐标，应从绝对地址的 128 B 槽号中扣掉起始槽号，再模 8 得到相对行号。比如在起始行读逻辑段 0，正确相位是 (1−1) mod 8 = 0，地址为 **0x1080**。若误从周期边界算起，相位为 1，会读到 **0x1090**，那里放的是 A[0,8]。这个公式推演的是本例显式从面板首行重启排列的软件写入者。若由 TMA 写未对齐到完整周期的面板，CUDA 还规定了随目标地址变化的写入相位，须先按实际生产者确定排布。[CUDA 的 TMA swizzle 起点示例](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#tma-swizzle)

### 同一基址上的两种写入者

让 TMA 向同一块从 0x1080 开始的 shared 空间写 128 B 宽的行，16 B 为一段。CUDA 对此模式给出的偏移是 (目的基址 / 128) mod 8，这里为 1。逻辑段 x 在第 y 行落到 `x XOR ((y+1) mod 8)`。软件若选择在面板首行重新开始图案，则用 `x XOR (y mod 8)`。两者都保持行内一一对应，却把同一逻辑数据放进不同的格子。

| 同一个逻辑段 | 软件在首行重启 | TMA 按目的地址写入 |
|---|---:|---:|
| 第 0 行、第 0 段 | 0x1080 | 0x1090 |
| 第 0 行、第 1 段 | 0x1090 | 0x1080 |
| 第 1 行、第 0 段 | 0x1110 | 0x1120 |

让第 0 行两个段首分别装 3 和 11。生产者换成 TMA、消费者却继续按“这里重启”取 0x1080，就会把 11 当成 3。构造 WGMMA 描述符前，要沿实际写入布局确定模式原点；若把两种生产者都改到 1024 B 对齐的目的基址，offset 回到 0，这个错误便会在测试中消失。这里逐地址核对的是公开寻址公式。[CUDA 的 TMA swizzle 定义和目的基址要求](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#tma-swizzle)

还有一种情况根本没有搬动数据。生产者只写一次，而第二条矩阵指令在同一面板里切下一段 K。这时新描述符要指向另一段，已经写入的排列继续沿用。下面这对实际指令恰好能把这两种变化分开。

## 6. 沿一条真实 WGMMA 追到输出寄存器

### A、B 沿 K 前进的距离

Triton 的这个 GEMM搬入一块 64×32 FP16 的 A 和一块 32×64 FP16 的 B，沿 K 每 16 项发出一条 `m64n64k16`。于是同一份 shared 面板产生了两组描述符。只看 A，普通行宽是 64 B，编译器为它选择 64 B swizzle。第一段从 k=0 开始，第二段从 k=16 开始，第一行的新起点相距 16×2 = **32 B**。从这条预测出发，再读 PTX 里的常数就有意义了。[这次编译的 shared 布局与矩阵操作](../../../../../examples/triton/results/modern_matrix/sm90_s1/mma.mlir)

| 来自实际 PTX 的描述符常量部分，转为十六进制 | 布局位 | SBO | 相对各自运行时 shared 基址增加的字节 |
|---|---|---:|---:|
| 第一条的 A，`0x8000002000000000` | 64 B swizzle | 512 B | 0 |
| 第二条的 A，`0x8000002000000002` | 64 B swizzle | 512 B | 32 |
| 第一条的 B，`0x4000004000000000` | 128 B swizzle | 1024 B | 0 |
| 第二条的 B，`0x4000004000000080` | 128 B swizzle | 1024 B | 2048 |

前面一直在画 A 的 **K-major** 布局，16 B 短段沿 k，八个短段沿 m 叠放。这里 B[k,n] 采用 **MN-major**，对 B 而言连续的是 n，八个短段沿 k 叠放，每行 64 个 FP16，共 128 B。因此 B 的 SBO=1024 B 跨八个 k，第二段跨十六个 k，恰好是 2048 B。本例 B 每个 128 B 短面板刚好覆盖全部 64 列，表中的 SBO 已足以定位下一个八行组。A 前进 32 B 时，起点字段增加 2；两份 A 描述符的位 51…49 都为 0。在这个例子里，切片改变了起点，仍然使用原来的 swizzle 相位。[实际 PTX 的地址和操作数](../../../../../examples/triton/results/modern_matrix/sm90_s1/kernel.ptx) · [Triton 从切片偏移构造描述符](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAHelpers.h#L161-L184)

### 一条指令的输入与部分和

这是第一条 PTX 的操作数顺序，花括号中用省略号缩写了连续的 32 个寄存器。第二条只把两份描述符换成 %rd22、%rd23，继续更新这组结果。

```text
wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16
    {%r100, %r101, …, %r131}, %rd20, %rd21, %p9, 1, 1, 0, 1;
```

从右端读，最后的 **0, 1** 分别控制 shared 输入 A、B 的转置解释，因此这条 FP16 指令能取 K-major 的 A、MN-major 的 B。矩阵乘法的下标关系始终是 A[m,k] × B[k,n]，转置位改变的是怎样解释现有字节。密集 FP16/BF16 的 SS 形式提供这两个立即数；RS 的寄存器 A 遵循固定片段布局。换成密集 FP8、INT8 或 TF32 WGMMA，相应指令形式没有这些转置操作数，shared 输入需要满足 K-major 要求。例如要把相同的 B 改为 FP8，需要在生产端重新安排 B 的物理布局。[PTX 的各类型 WGMMA 签名](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma)

转置位之前的 **1, 1** 是两个输入的符号乘数，取 +1 保持原值，取 −1 使相应输入取负。`%rd20` 和 `%rd21` 决定从哪里取得这些值。`%p9` 则控制是否使用旧 D。为假时结果是 AB，为真时结果是 D + AB。若设计新循环，可让首个 K 段忽略旧 D，后续各段再累加。这份实际 PTX 在循环外先把 %r100 置零并将零复制到其余 31 个累加寄存器，循环内执行 `mov.pred %p9, -1`，因此**两条都累加**。离线反汇编的两条 `HGMMA.64x64x16.F32` 都读写 R24 起始的寄存器组，并带有 `.tnspB`。配套探针把谓词设为假，生成的 HGMMA 在此处使用 RZ（零寄存器）。这给出了检查旧 D 依赖的方法；节省了几条机器指令还得看完整的初始化与循环。[实际 PTX](../../../../../examples/triton/results/modern_matrix/sm90_s1/kernel.ptx)

### 谁持有 D[9,5]

64×64 的 D 有 4096 个 FP32 值，128 个线程各持 32 个，恰好对应每个线程的 %r100…%r131。还需要知道这 32 个值各自属于哪一行、哪一列。先沿 M 划分。warp 0 持有第 0…15 行，warp 1 持有 16…31 行，warp 2 持有 32…47 行，warp 3 持有 48…63 行。每个 warp 再沿 N 把自己的区域切成 16×8 的小块。块内沿用 C1 的持有关系，每个 lane 得到两行、每行两个相邻列，共四个字。每向右移动八列，同一个 lane 接着用下四个字。[PTX 的 FP32 输出片段图](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-register-fragment-wgmma-64n16) · [CuTe 的线程与值步长](https://github.com/NVIDIA/cutlass/blob/v4.5.2/include/cute/atom/mma_traits_sm90_gmma.hpp#L395-L406)

在每个 16×8 块里，每四个 lane 负责一对相隔八行的输出，四个 lane 分别持有列对 (0,1)、(2,3)、(4,5)、(6,7)。选中持有者后，行在下半块就跳过两个字，列为奇数就再前进一个字。任意坐标的持有者都可以这样反推。

```text
warp = m // 16
lane = 4 × (m % 8) + (n % 8) // 2
i    = 4 × (n // 8) + 2 × ((m % 16) // 8) + n % 2
```

例如 warp 0 的 lane 6 持有下表中的全部元素。d[i] 表示该线程操作数列表中的第 i 个字。

| | n=4 | n=5 | n=12 | n=13 |
|---|---|---|---|---|
| m=1 | d[0] | d[1] | d[4] | d[5] |
| m=9 | d[2] | **d[3]** | d[6] | d[7] |

这样，D[9,5] 属于 warp 0、lane 6、d[3]，对应本例的 %r103。沿 M 下移 32 行到 D[41,5]，改由 warp 2 的 lane 6 持有；再沿 N 右移八列到 D[41,13]，仍是同一线程，改用 d[7]。K 增长时部分和继续留在原槽里，N 增长时每个线程必须保留更多槽。这解释了为什么扩大 N 会把每线程 D 的开销从 4 个字推到 32 个、再到 128 个字。

对 kernel 作者，这里有两个直接的选择。输入搬到 shared 后，大 N 的消费者仍可能比负责 TMA 的生产者需要更多寄存器；Hopper 可以在满足配额条件时用 `setmaxnreg` 在同一 CTA 内调整两种角色的额度。若目标换成支持 `tcgen05` 的 Blackwell SM100，还可以把矩阵累加留在 TMEM，等 epilogue 再将结果取回寄存器。Hopper 的本例则在下一段 K 来时继续读写同一组 D。同一时刻，异步 WGMMA 可能仍在读 shared 输入槽，生产者也得保留这块存储。生产者何时能覆盖它，需要下一篇的分组与等待协议来判断。[Hopper 的角色与寄存器分配](../async_pipeline/warp_roles) · [SM100 的 TMEM 结果](./blackwell_tmem) · [WGMMA 的完成与槽位归还](./wgmma_groups)

## 换一组条件

1. 使用第 2 节右图的无 swizzle 生产者，只把消费者的 LBO 误设为 128 B，SBO 仍为 128 B。A[9,2] 和 A[9,10] 哪个还能读对？另一个会和哪个坐标共用一个地址？先算出两个地址，再对照砖图。
2. 在 128 B 模式中分别计算 A[6,3] 与 A[6,11] 的物理偏移。这两个值换到行 7 后，谁的地址更小？同一行中将逻辑列号增加八，可以让物理地址减少。
3. 对第 6 节的两份 A 描述符，假如后端将第二份按 **16 B** 而非 **32 B** 前移，第一行会从哪个 k 开始读？两条指令计算的 K 区间会出现怎样的重叠或遗漏？

4. 将第 6 节的 N 从 64 改为 128，K 和 M 保持。要多保留多少 FP32 寄存器/线程？D[41,21] 的 warp、lane 和 d 下标是什么？

<details>
<summary>展开核对</summary>

1. A[9,2] 仍在 148 B。读取 A[9,10] 时消费者算出 128 + 128 + 20 = 276 B，右图在那里放的是 A[17,2]。
2. 第 6 行的物理段分别为 6、7，偏移为 870、886 B。第 7 行的物理段分别为 7、6，偏移为 1014、998 B，顺序反转。
3. 面板第一行的 swizzle 段号不变。偏移 16 B 对应 k=8；第一行的两个窗口成为 [0,16) 和 [8,24)，重复 k=8…15，遗漏 k=24…31。
4. 每线程从 32 个增加到 64 个，多 32 个。D[41,21] 落在 warp 2、lane 6；相对表中的 D[9,5] 向右两个小块，是 d[3+2×4] = d[11]。

</details>

CPU 程序按不同顺序实现了生产者铺砖和消费者寻址，还可以核对 0x1080 处重启的模式、同一 A 面板的两段 K 以及 D 的线程归属。对应的 Hopper 探针让 B 依次选出两半 K，能检查两种起点下实际算出的每个 D。探针已为 sm_90a 离线编译，本章的数值是 CPU 参考，Hopper 设备结果与吞吐尚待实测。[坐标核验程序](../../../../../examples/hardware/gpu/tensor_core/hopper_layout.py) · [Hopper 数值探针](../../../../../examples/hardware/gpu/tensor_core/hopper_layout_probe.cu)
