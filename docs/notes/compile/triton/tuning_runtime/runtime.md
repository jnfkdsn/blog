---
order: 20
title: 装载、参数打包与 Kernel 启动
---

# 装载、参数打包与 Kernel 启动

编译结束时，Triton 已得到 cubin 和描述 kernel 的元数据。执行一次计算还需要补齐另一组信息：本次输入输出的设备地址、运行参数、program 网格，以及提交到哪条 stream。

运行时把这两组信息接起来：**先把二进制装载成驱动函数句柄，再按编译签名提取本次实参，最后把函数、参数和执行配置交给 CUDA driver。** 后续调用可以沿用同一份机器代码和句柄，每次仍提交新的计算。

## 1. 二进制怎样成为可调用函数

### 1.1 编译对象中已经有什么

`triton.compile` 返回的 `CompiledKernel` 保存阶段文本、二进制以及元数据。编译选项决定目标架构、warp 数和特化常量；后端写入 shared 需求、额外 scratch 大小和入口函数名。

[实际观察实验](../../../../../examples/triton/kernel_runtime/observe.py)沿用上一章的仿射运算：

```python
@triton.jit
def affine(x,y,scale,bias,n,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(x+i,i<n,other=0)
    result=value*scale+bias
    tl.store(y+i,result,i<n)
```

编译为 `BLOCK=256、num_warps=4、sm_89`。x/y 是 FP32 指针，scale/bias 是 FP32 标量，n 是 i32；这五项都在运行时传入。编译刚返回时，实验记录 `module=None、function=None`，但 `kernel.asm['cubin']` 已有完整二进制。

### 1.2 首次初始化句柄

调用 `kernel[(gridX,gridY,gridZ)]` 会进入 [`_init_handles`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py#L450)。其第一项判断是：

```python
        if self.module is not None:
            return
```

首次执行时，运行时准备 launcher、检查 shared 等资源需求，再调用后端 `load_binary`。NVIDIA 的 [`loadBinary`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.c#L267)在当前设备上下文中完成：

```c
  CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(cuModuleLoadData(&mod, data));
  CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
      cuModuleGetFunction(&fun, mod, name));
```

mod 表示装载的代码模块，fun 表示其中命名的 kernel 入口。随后驱动查询真实寄存器数、local memory 和最大线程数，运行时据此检查启动配置。该对象保留模块和函数句柄，后续调用直接通过已有句柄提交。

这里有两种不同层次的复用：编译缓存复用某组源码、特化与配置生成的产物；已装载对象复用当前上下文中的驱动句柄。下面的实验只编译一次并持续持有同一个对象，直接观察后一条路径。

## 2. Python 实参怎样变成设备参数

### 2.1 签名规定提取方式

固定版本的 [`CudaLauncher`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.py#L271)使用通用 C 启动器。初始化时由签名生成两份小型元数据：一份标记普通参数、constexpr 和嵌套 tuple，一份说明每个设备参数使用哪种类型提取器。

`make_kernel_signature` 展平签名后过滤编译常量：

```python
    kernel_signature = [x for x in flat_signature if x != "constexpr"]

    return triton.runtime.driver.active.utils.build_signature_metadata(kernel_signature)
```

当前签名对应 `pointer、pointer、FP32、FP32、i32` 五种提取器。BLOCK 的值 256 已经写进设备程序的块大小和索引表达式。实验在 Python 调用中保留第六项 BLOCK，C 启动器通过 constexpr 标记跳过它。

### 2.2 指针和标量按不同方式转换

[`extractPointer`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.c#L1052)对张量调用 `data_ptr()`，取得设备地址，并查询地址是否可由 CUDA 访问。数组元素留在设备存储中，参数中只放起始地址。

FP32 提取器把 Python 浮点数转换成 32 位表示：

```c
bool extractFP32(void *ptr, PyObject *obj) {
  double temp_double = PyFloat_AsDouble(obj);
  float f32 = (float)temp_double;
  *((uint32_t *)ptr) = *(uint32_t *)&f32;
  return PyErr_Occurred() == NULL;
}
```

因此 Python 中同样是一个对象，张量贡献的是地址，scale/bias 贡献的是数值字节。n 按 i32 提取，进入设备后用于尾部比较。

### 2.3 参数数组与隐藏 scratch

C 的 `launchKernel` 为每个参数准备宿主端存储，用 `params` 数组保存这些存储的地址。对于 x，参数存储中装着“设备指针的值”，`params[0]` 指向这份宿主存储。CUDA driver 据此取得设备调用所需的实参。

当前后端还统一追加 global scratch 和 profile scratch 两个指针。仿射运算对二者的需求均为 0，launcher 传入空指针。于是 [真实 PTX 入口](../../../../../examples/triton/results/kernel_runtime/kernel.ptx)有七项参数：

```ptx
.visible .entry affine(
	.param .u64 .ptr .global .align 1 affine_param_0,
	.param .u64 .ptr .global .align 1 affine_param_1,
	.param .f32 affine_param_2,
	.param .f32 affine_param_3,
	.param .u32 affine_param_4,
	.param .u64 .ptr .global .align 1 affine_param_5,
	.param .u64 .ptr .global .align 1 affine_param_6
)
.reqntid 128
```

| 位置 | 当前值的含义 | 由谁提供 |
|---|---|---|
| 0、1 | x、y 的设备基址 | 调用方张量 |
| 2、3 | scale、bias 的 FP32 值 | 本次调用 |
| 4 | 有效元素数 n | 本次调用 |
| 5、6 | 两类 scratch 指针，本例为 null | launcher |

`.reqntid 128` 来自四个 warp。BLOCK=256 则决定每个 program 处理多少逻辑元素，两个数分别描述线程数和工作量。

## 3. 网格、线程与 stream 怎样交给驱动

### 3.1 一次调用的配置

n=1000、BLOCK=256 时，调用方选择 grid=(4,1,1)。四个 program 分别负责 0..255、256..511、512..767、768..1023，最后 24 个位置由 mask 关闭。

C 的 [`_launch`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.c#L968)构造配置：

```c
    config.gridDimX = gridX * num_ctas;
    config.gridDimY = gridY;
    config.gridDimZ = gridZ;

    config.blockDimX = 32 * num_warps;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.sharedMemBytes = shared_memory;
    config.hStream = stream;
```

本例 `num_ctas=1`，实际 grid 为 4 个 CTA，每个 CTA 128 线程，动态 shared 为 0。配置和参数数组最后一起传入：

```c
    CUDA_CHECK(cuLaunchKernelExHandle(&config, function, params, 0));
```

[CUDA driver 的启动接口](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html)将函数、网格、线程配置、shared、stream 和参数联系起来。高级 cluster 或协作启动还会增加相应配置属性。

### 3.2 同一代码处理新输入

实际事件记录如下；编号为观察脚本分配的稳定标识，便于比较复用关系：

| 事件 | n | gridX | 输入/输出指针编号 | 函数编号 | 结果 |
|---|---:|---:|---|---:|---|
| 首次装载 | — | — | — | 1 | 得到函数句柄 |
| 第一次启动 | 1000 | 4 | 1 / 2 | 1 | `2x+3`，数值及哨兵通过 |
| 第二次启动 | 513 | 3 | 3 / 4 | 1 | `-x+4`，数值及哨兵通过 |
| 指定另一条 stream | 1000 | 4 | 5 / 6 | 1 | `3x-2`，依赖与数值通过 |

装载只出现一次，地址、标量和网格随调用变化。机器代码中的 n 是运行参数，因此这几次执行共享同一份代码；每次设备仍会读取对应地址、计算并写回。

网格由调用方提供，driver 不会依据 n 自动补足 program。实验另将 n=1000 的 gridX 改为 1：前 256 项正确，其余 744 个有效元素仍保持输出初值。mask 负责阻止多余访问，完整覆盖则依靠正确网格。

## 4. 异步提交与数据就绪

### 4.1 调用返回时工作可能仍在排队

运行时完成参数提取后提交 kernel，宿主可以继续执行。stream 组织设备操作的顺序：同一 stream 中，后续操作可以消费前面操作写出的结果；跨 stream 时要建立相应依赖。

实验先在当前 stream 准备 x、out，再使用另一条 stream 执行。关键交接代码为：

```python
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        done=torch.cuda.Event()
        with torch.cuda.stream(stream):
            kernel[(4,1,1)](x,out,3.,-2.,n,256,stream=stream.cuda_stream)
            done.record(stream)
        torch.cuda.current_stream().wait_event(done)
```

第一次等待确保输入初始化先于 kernel。事件记录在 kernel 后面，当前 stream 等待该事件后，后续检查才消费 out。实验一直保留输入输出引用直至完成；框架若提前释放或复用 buffer，还需要相应的 allocator 生命周期管理。

### 4.2 三种计时回答三个问题

| 测量范围 | 怎样划定 | 适合观察 |
|---|---|---|
| 首次可调用 | 从编译/装载开始到首次完成 | 编译与初始化开销 |
| 宿主提交 | CPU 时钟围住调用，不等待设备 | 参数处理、launcher 与提交成本 |
| 设备执行 | 同一 stream 的设备事件或 CUDA Graph 计时 | 已准备好产物的执行时间 |

若要测完整请求延迟，范围还应包含实际需要的准备与等待。把首次编译时间混进稳定 kernel 耗时，会掩盖设备执行变化；只测异步调用的 CPU 返回时间，则主要看到提交过程。

## 5. CUDA Graph 复用的是提交结构

重复执行相同地址和调用结构时，上层可以捕获 CUDA Graph，让后续调用直接重放设备工作。Triton kernel 仍使用已编译代码，设备仍重新计算；省去的是反复经过部分 Python/C 启动组织的工作。

实验捕获一次 `2x+3`，保留固定 xg/yg。随后依次把 xg 改成 `arange(1000)+0、+5、+9`，重放三次，三次结果都与新输入对应。观察到：

- 捕获期间，Triton Python launcher 收到一次启动请求。
- 三次 replay 没有增加该 launcher 的请求记录。
- 输入输出地址固定，输出随输入内容变化。

这条路径由 PyTorch 的 CUDA Graph 对象提交重放。前面 GEMM/Attention 的计时使用这种方式组织重复设备序列，其测量范围与普通 Python 调用循环有所不同。

## 6. 观察与局部任务

从工作区根目录、已激活 GPU Python 环境运行：

```bash
python blog/examples/triton/kernel_runtime/observe.py
```

[报告](../../../../../examples/triton/results/kernel_runtime/report.json)保存装载、参数、stream 与函数复用关系；[实验说明](../../../../../examples/triton/kernel_runtime/README.md)说明运行范围。另有 CPU 张量作为指针的反例：参数提取阶段报告 `Pointer argument cannot be accessed from Triton (cpu tensor?)`，请求在设备启动前被拒绝。

1. 对照 PTX 的七个参数和 Python 的六项实参，逐项说明哪一项在编译时消失、哪两项由运行时追加，指出 y 的存储由谁分配。
2. 在脚本副本的两次常规调用中，将 n 改为 257、1025，继续根据 n 计算 grid。预测网格和最后一个 program 的有效长度，再用 `--out blog/examples/triton/kernel_runtime/runs/lengths` 核对句柄复用、数值与哨兵。
3. 纯思考：CUDA Graph 捕获后，重新给 Python 变量 xg 绑定另一块设备张量，与向原 xg 的存储中写入新数据，有什么区别？

## 7. 接口与边界

此处固定 Triton 3.8.0 的 NVIDIA 通用 C launcher；其他版本的生成式 launcher、其他后端及框架封装要按相应源码追踪。当前签名和 target 在编译时明确给定，直接调用 `CompiledKernel` 时，调用方需保持 dtype、指针对齐等编译约束。普通 `@triton.jit` 入口的特化与缓存选择见[特化章节](../frontend/specialization.md)。

观察脚本在本进程临时包装装载和启动接口，只记录参数并转交原实现；未修改驱动或上游源码。当前实验验证调用关系和结果，未比较 Python 启动与 Graph replay 的性能收益。需要额外 global scratch 的分配及生存期在[全局临时区](../memory/global_scratch.md)中展开。
