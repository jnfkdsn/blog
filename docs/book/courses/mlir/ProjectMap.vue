<script setup>
import {ref} from 'vue'
const tab=ref(0), both=ref(false)
const routes=['标量编译器','张量与 CPU','其他工程']
const others=[
  ['37 · 单独的导入器','torch.export → 静态 f32 矩阵乘 → Linalg','直接生成 mm.mlir，没有经过另一条路线的 lesson.matmul_bias。'],
  ['54–58 · 设备','四项轮转 → GPU 核函数 → PTX 与宿主启动','输入是 exchange.mlir。这里没有把前面的矩阵函数换一个目标重新编译。'],
  ['59–62 · 工具','故障输入 → 缩减、重放与诊断','另有方言升级和插件工程，可以按需进入。'],
  ['63–65 · 互操作','广播、重标度、稀疏循环','三个独立输入。StableHLO 往返和 TOSA 转换分别运行。'],
  ['66–69 · 研究','比较消除实验复用标量编译器','转置实验另从 Triton 内核出发。音频窗口留给读者设计。'],
  ['70–72 · 算子','三组独立的 MLIR 实现 → CPU','可比较实现及其生成代码。算法由作者和读者设计，编译器没有从一个模型自动推导出全部算法。']
]
</script>

<template>
  <section class="bench atlas" aria-label="MLIR 课程实验依赖图">
    <strong>实验之间传递了什么</strong>
    <div class="bar">
      <button v-for="(s,i) in routes" :key="s" :aria-pressed="tab===i" @click="tab=i">{{s}}</button>
    </div>
    <div aria-live="polite">
      <div v-show="tab===0" class="diagram">
        <div class="node"><small>沿用第 8 章的前端</small>decide.toy → 带名字绑定的语法树</div>
        <div class="step">↓ 生成 SCF，识别限幅</div>
        <div class="node common"><small>9–21 · 改写与方言</small>两版共用的 my.clamp</div>
        <div class="fork">
          <div class="node"><small>base</small>保留比较</div>
          <div class="node"><small>fast · 22–26</small>按上界消去比较</div>
        </div>
        <div class="step">↓ 两版分别编译</div>
        <div class="node"><small>27–34 · 转换与交付</small>控制流图 → LLVM → 两份共享库</div>
        <div class="result">同一棵树还交给解释器。第 34 章比较三次执行的返回值和外部调用记录。</div>
      </div>
      <div v-show="tab===1" class="diagram">
        <div class="node"><small>35–37 · 矩阵乘法与列偏置</small>lesson.matmul_bias → C = AB + D，Z = C + b</div>
        <div class="step">↓ 分解成两个结构化操作</div>
        <div class="node common">structured.mlir
          <div class="bar outputs">
            <button :aria-pressed="!both" @click="both=false">只返回 Z</button>
            <button :aria-pressed="both" @click="both=true">返回 C 和 Z</button>
          </div>
          <small>{{both?'@both · 加偏置时要保留原来的 C':'@last · 可以沿用 C 的存储加偏置'}}</small>
        </div>
        <div class="fork">
          <div class="node"><small>38–44 · 基线</small>缓冲化<br>↓<br>CPU 调用</div>
          <div class="node"><small>45–50 · 调度</small>张量分块<br>↓ tile.mlir<br>51–53 · 向量化</div>
        </div>
        <div class="result">调度从同一份张量程序重新出发。第 50 章用 3×4 和 4×5 的连续矩阵实测，基线和直接分块版各调用了 <b>{{both?2:1}} 次 malloc</b>。切换返回值再比较。</div>
      </div>
      <div v-show="tab===2" class="entries">
        <div v-for="[chapter,input,scope] in others" :key="chapter" class="node">
          <small>{{chapter}}</small><strong>{{input}}</strong><div>{{scope}}</div>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
@import './rewriting/workbench.css';
.atlas .bar {gap:.42rem}
.atlas button {font-size:.87rem;padding:.26rem .53rem}
.atlas button[aria-pressed=true] {background:var(--vp-c-brand-soft)}
.diagram {text-align:center}
.diagram .node {text-wrap:balance}
.atlas .node {background:var(--vp-c-bg);padding:.52rem .4rem;border:1px solid var(--vp-c-divider);border-radius:9px;min-width:0}
.atlas .outputs {justify-content:center;margin:.32rem 0}
.atlas .common {border-color:var(--tone);background:var(--vp-c-brand-soft)}
.atlas .step {font-size:.83rem;color:var(--vp-c-text-2);padding:.23rem 0}
.atlas .fork {position:relative;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem;padding-top:1.55rem}
.fork::before,.fork::after {content:'';position:absolute;top:0;height:.75rem;left:50%;border-left:1.5px solid var(--tone)}
.fork::after {left:calc(25% - .2rem);right:calc(25% - .2rem);top:.74rem;border:1.5px solid var(--tone);border-bottom:0;border-radius:.35rem .35rem 0 0}
.atlas .result {font-size:.89rem;text-align:left}
.atlas .entries {display:grid;gap:.48rem;font-size:.87rem}
.atlas .entries .node {padding:.65rem .78rem}
.atlas .entries small {color:var(--tone)}
@media(min-width:640px){.atlas .entries{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:460px){.atlas {font-size:.86rem}.atlas .bar button {font-size:.8rem;padding:.25rem .37rem}}
</style>
