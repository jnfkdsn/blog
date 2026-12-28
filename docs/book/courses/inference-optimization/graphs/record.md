---
description: 把两条 CUDA 流上的事件次序画成四个内核节点，区分依赖、调度和流捕获。
keywords: CUDA Graph、Stream Capture、流捕获、CUDA Event、跨流依赖、有向无环图、cudaGraphGetEdges
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Fork from './Fork.vue'
</script>

# CUDA Graph 怎样从两条流捕获一张依赖图

第 13 章只重放了两个相连的注意力内核。若所有工作都在同一条流里，看上去只须记住一份调用清单。给程序加一条流，清单就不够了。

考虑一个只有四步的计算。每一步用单独的内核，暂时让每个内核只算一个整数，便于从结果反查输入。

$$
r=kx,\qquad u=r+3,\qquad v=r^2,\qquad y=u+v.
$$

`shift` 算 $u$，`square` 算 $v$。它们都读 `project` 写出的 $r$，却各自写不同的地址。两者谁先完成都可以。最后的 `join` 要等它们都完成。

## 用流与事件表达分支和汇合

[CUDA 程序](../../../../../examples/inference-optimization/graphs/binding.cu)预先创建了两条非阻塞流 `a` 和 `b`。把起点、一个分支和汇合点放在 `a` 上，另一个分支放在 `b` 上。下面省去错误检查。

```cpp
cudaStreamBeginCapture(a, cudaStreamCaptureModeGlobal);
project<<<1,1,0,a>>>(p,k,r);
cudaEventRecord(ready,a);
cudaStreamWaitEvent(b,ready);
shift<<<1,1,0,a>>>(r,u);
square<<<1,1,0,b>>>(r,v);
cudaEventRecord(done,b);
cudaStreamWaitEvent(a,done);
join<<<1,1,0,a>>>(u,v,y);
cudaStreamEndCapture(a,&g);
```

先只沿 `a` 看。同一条流保证 `project` 在 `shift` 之前，`shift` 在 `join` 之前。再把 `b` 加回来。它等待 `ready`，所以 `square` 必须晚于 `project`。它记录 `done`，而 `a` 在 `join` 前等待这个事件，所以 `square` 也必须早于 `join`。

<Fork />

主机明明先提交 `shift`，然后才提交 `square`。图上为何不从前者画一条边到后者？两个提交分属不同流，没有建立这条设备依赖。把主机调用顺序照抄成一条链会限制本来合法的执行次序。实际运行是否重叠，还取决于可用资源和调度。这里的单线程内核只用于观察依赖关系。

## 捕获得到的究竟是什么

流捕获期间，参与捕获的操作被记录到图。常规的核启动在这里留下节点，不会当场把这些节点的结果算出来。记录 `ready` 时，事件代表捕获流里已经排在前面的工作。另一条流等待它，便接入同一次捕获。最后还要回到最初的流结束捕获。

`cudaStreamEndCapture` 返回 `cudaGraph_t`。程序用 `cudaGraphGetNodes` 和 `cudaGraphGetEdges` 读取它，再按核函数把节点标成 0 到 3。[实际导出的边](../../../../../examples/inference-optimization/results/graphs/binding.json)是

```text
0 → 1     0 → 2
1 → 3     2 → 3
```

两个记录、两个等待在这份图里体现为依赖。没有多出四个要执行的事件节点。CUDA 也支持需要保留外部事件操作的情形，本例只用普通事件在捕获内部连边。

若删去 `a` 对 `done` 的等待，按普通执行理解，`join` 可能在 $v$ 写好之前读取它。作为这里的流捕获，还有更早的失败。[CUDA 的跨流捕获规则](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#cuda-graphs)要求加入捕获的其他流在结束前汇回发起流。少了这次汇合，程序连这份图都拿不到。

## 图上没有自动补出的数据边

两次内核调用里相同的指针只是参数。这里的 CUDA 图没有解析四个核函数，替程序员推导读写集合。假如把 `shift` 和 `square` 都改成就地覆盖 $r$，原有两条分支将发生冲突。两条边都通往 `join`，也只能保证汇合时它们都已经完成，不能恢复分支各自应当读到的输入。

这和[编译器分析切口两侧的读写](../partition/dependence.md)相互补充。编译器可以依据操作语义改变调度。运行时捕获的则是这次实际提交所表达的依赖。接下来还要把这份依赖图变成能启动的对象。
