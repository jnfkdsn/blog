---
order: 30
title: Vector 算子与 Host Tiling
updated: 2026-12-14
---

# Vector 算子与 Host Tiling

本章属于 [Ascend C 算子编程](./)。示例沿用原笔记的 CANN 社区版 8.3.RC1.alpha001；工程接口与芯片约束需以实际版本为准。

## Vector 算子模板

以两个连续的 `half` 数组相加为例。每个核处理一段数据，每次处理一个 tile，通过队列串联搬入、计算和搬出。

下面只写 **32 B 对齐的连续搬运路径**。按 CANN 社区版 8.3.RC1.alpha001 [普通数据搬运表 6](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/API/ascendcopapi/atlasascendc_api_07_0102.html)，`DataCopy(dst, src, count)` 的 `count` 是元素个数。搬运量按 32 B 向下取整，所以每次搬入、搬出的 `half` 数都应是 16 的倍数。本例的 UB 起址需按 32 B 对齐，GM 起址按 `half` 的 2 B 对齐。

Host 只在以下条件成立时启动这个 kernel。

- `x`、`y` 各有 `totalLen` 个可读元素，`z` 有同样多的可写元素，输出区与输入区不重叠。长度能用 `uint32_t` 表示。
- `totalLen` 为正且能被 16 整除。空输入直接结束，其余非对齐输入走下文的尾块处理路径。
- 按目标设备允许的核数选取 `1 ≤ blockDim ≤ totalLen / 16`。每个核至少分到一组 16 个元素。

```cpp
#include "kernel_operator.h"

#define GM_ADDR __gm__ uint8_t*

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t TILE_LENGTH = 1024;
constexpr uint32_t GROUP_SIZE = 32 / sizeof(half);
static_assert(TILE_LENGTH % GROUP_SIZE == 0, "tile must contain whole groups");

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLen)
    {
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t groups = totalLen / GROUP_SIZE;
        uint32_t base = groups / blockNum;
        uint32_t extra = groups % blockNum;
        // 前 extra 个核各多领一组，offset 和 blockLen 仍以元素计。
        uint32_t before = blockIdx * base + (blockIdx < extra ? blockIdx : extra);
        uint32_t offset = before * GROUP_SIZE;
        this->blockLen = (base + (blockIdx < extra ? 1 : 0)) * GROUP_SIZE;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + offset, this->blockLen);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + offset, this->blockLen);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z) + offset, this->blockLen);

        pipe.InitBuffer(xQue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(yQue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(zQue, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t loop = blockLen / TILE_LENGTH + (blockLen % TILE_LENGTH != 0);
        for (uint32_t i = 0; i < loop; ++i) {
            uint32_t len = GetTileLen(i);
            CopyIn(i, len);
            Compute(len);
            CopyOut(i, len);
        }
    }

private:
    __aicore__ inline uint32_t GetTileLen(uint32_t tileIdx) const
    {
        uint32_t offset = tileIdx * TILE_LENGTH;
        uint32_t remain = blockLen - offset;
        return remain > TILE_LENGTH ? TILE_LENGTH : remain;
    }

    __aicore__ inline void CopyIn(uint32_t tileIdx, uint32_t len)
    {
        AscendC::LocalTensor<half> xLocal = xQue.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = yQue.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[tileIdx * TILE_LENGTH], len);
        AscendC::DataCopy(yLocal, yGm[tileIdx * TILE_LENGTH], len);
        xQue.EnQue(xLocal);
        yQue.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        AscendC::LocalTensor<half> xLocal = xQue.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = yQue.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = zQue.AllocTensor<half>();
        AscendC::Add(zLocal, xLocal, yLocal, len);
        xQue.FreeTensor(xLocal);
        yQue.FreeTensor(yLocal);
        zQue.EnQue(zLocal);
    }

    __aicore__ inline void CopyOut(uint32_t tileIdx, uint32_t len)
    {
        AscendC::LocalTensor<half> zLocal = zQue.DeQue<half>();
        AscendC::DataCopy(zGm[tileIdx * TILE_LENGTH], zLocal, len);
        zQue.FreeTensor(zLocal);
    }

private:
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> xQue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> yQue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> zQue;
    uint32_t blockLen = 0;
};

extern "C" __global__ __aicore__
void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLen)
{
    KernelAdd op;
    op.Init(x, y, z, totalLen);
    op.Process();
}
```

### 分核后仍然对齐吗

以 1040 个 `half` 为例。单核处理时，第一块搬 1024 个，尾块搬 16 个，正好 32 B。换成两核，若直接平分成 520 个，虽然总长度对齐，每核却都要搬 1040 B，除以 32 余 16 B。

代码先把 1040 个元素看成 65 组。两核各分 32 组，余下的一组给核 0。核 0 处理 `[0, 528)`，核 1 处理 `[528, 1040)`。任意核的起点都是前面各核组数之和乘以 16，所以分段相接且互不重叠。每段长度和完整 tile 长度都是 16 的倍数，相减后尾块仍满足搬运要求。

`InitBuffer` 的容量按字节给出，每块为 `1024 × 2 = 2048 B`。三个队列各申请两块，共需 12 KiB 数据空间。每次从满足 32 B 对齐的本地块首地址开始读写。若改用 `local[k]`，还要检查偏移 `k × 2 B` 是否保持对齐。

### 如果只剩一个元素

单核处理 1025 个 `half` 时，前 1024 个仍可照常搬运。最后一个元素只有 2 B，按普通连续搬运规则向下取整后为 0 B。若把尾块 `count` 改成 16，访问区间就变成 `[1024, 1040)`，多读或多写了 15 个元素。给向量加法加 mask 也无法缩小这两次输入搬运和一次输出搬运的访问范围。

支持 [`DataCopyPad`](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/API/ascendcopapi/atlasascendc_api_07_0265.html) 的目标可以另写尾块分支，让一个核负责最后一个元素。这里有两种不同的计量单位。

- 搬运长度按**字节**计。两路搬入和一路搬出的 `DataCopyExtParams` 都设 `blockCount = 1`、`blockLen = 2`，对应 GM 中一个有效的 `half`。
- 补齐长度按**元素**计。每路在 UB 预留对齐的 32 B。搬入时使用 `DataCopyPadExtParams<half>{true, 0, 15, 0}`，在右侧补 15 个零，共补 30 B。逐元素加法可处理这 16 个位置，搬出时只向 GM 写有效的 2 B。

上面的 kernel 只实现了整组路径。目标不支持非对齐接口时，可以由 Host 为输入和输出分别分配独占的 1040 个元素，初始化输入的填充区，按 1040 个元素启动，最后只取前 1025 个结果。这种补齐依赖额外的实际存储和逐元素计算的独立性。

### 模板检查点

- `offset` 和 `blockLen` 是否覆盖所有元素且无重叠？
- 尾块 `len` 是否小于等于 `TILE_LENGTH`，且搬入、搬出的长度与起址均符合所用接口约束？
- `AllocTensor/FreeTensor` 是否成对？
- `EnQue/DeQue` 顺序是否和流水依赖一致？

## Tiling

Tiling 将运行时 shape、dtype、format、芯片资源和算法参数转换成 kernel 侧参数。

Host 侧 tiling 一般负责：

- 根据输入 shape 计算 `totalLen`、每核数据量、tile 数量、尾块长度。
- 根据芯片 AIV/AIC 核数决定 `blockDim`。
- 根据 UB/L1/L0 容量决定 `TILE_LENGTH`、double buffer 个数、临时 buffer 大小。
- 根据 dtype/format 决定使用 Vector、Cube、高阶 API 或特殊数据搬运参数。
- 需要动态 shape 时，把这些结果写入 `TilingData`，kernel 侧读取后执行。

Tiling 参数检查：

1. 算子是 memory-bound 还是 compute-bound？
2. 单核一次 tile 需要多少输入、输出、临时 local memory？
3. double buffer 后 local memory 是否仍能放下？
4. 每个 tile 的搬运字节数是否满足对齐要求？
5. 尾块搬入和搬出是否都在分配范围内？计算中如何处理补齐的元素？
6. `blockDim` 是按 AIV 核数、AIC 核数，还是 AIV/AIC 组合数设置？

## 工程化开发流程

有两种常见入口：

| 方式 | 适用场景 | 特点 |
|---|---|---|
| Kernel 直调 | 独立验证 kernel、写 sample、做性能实验 | Host 侧手写 AscendCL 初始化和 kernel launch |
| 自定义算子工程 | 接入框架、动态 shape、正式算子包 | 需要原型注册、shape 推导、tiling、编译部署 |

自定义算子工程通常包含：

| 目录 | 内容 |
|---|---|
| `op_kernel` | Ascend C kernel 实现 |
| `op_host` | 原型注册、shape 推导、tiling、信息库 |
| `framework` | 框架适配层 |
| `CMakeLists.txt` / `build.sh` | 编译入口 |

工程化算子流程：

1. 写清楚算子数学定义、输入输出 shape、dtype、format。
2. 实现最小 kernel 直调版本，验证核心数据流。
3. 把静态常量改成 tiling 参数，支持动态 shape。
4. 用 CPU golden 或已有框架算子做正确性比对。
5. 接入 `op_host` 的 shape/tiling/proto 注册。
6. 执行 profiling，定位 GM 搬运、Vector/Cube 利用率、Scalar 控制、同步等待等瓶颈。
7. 逐步加入 double buffer、多核均衡、格式转换、融合计算。

## 官方资料

- [Ascend C 算子开发介绍](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0001.html)
- [HelloWorld 快速入门](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0004.html)
- [基于自定义算子工程的算子开发](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0006.html)
- [AI Core 基本架构](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)
- [SPMD 模型](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0013.html)
- [核函数](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0014.html)
- [抽象硬件架构](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0015.html)
- [编程范式](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/opdevg/Ascendcopdevg/atlas_ascendc_10_0016.html)
- [Ascend C API 列表](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/API/ascendcopapi/atlasascendc_api_07_0003.html)
- [DataCopy 普通数据搬运](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/API/ascendcopapi/atlasascendc_api_07_0102.html)
- [TQue 简介](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha001/API/ascendcopapi/atlasascendc_api_07_0137.html)
