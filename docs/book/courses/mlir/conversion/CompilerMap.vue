<script setup>
import { ref } from 'vue'

const current = ref(2)
const routes = [
  ['源解释', '解释器直接执行绑定后的树。它能独立判断分支和事件，但和两版代码共用前端。'],
  ['基线版', 'base/host.ll 仍有与 100 比较的指令和传入 404 的调用。这次执行不会走到它。'],
  ['优化版', 'fast/host.ll 已经没有传入 404 的调用。由 c 控制的那次分支和其中的调用都还在。']
]
</script>

<template>
  <section class="bench" aria-label="decide 的源解释和两条编译路径">
    <div class="bar">
      <button v-for="([label], i) in routes" :key="label"
        :aria-pressed="i === current" @click="current = i">{{ label }}</button>
    </div>
    <div class="diagram">
      <div class="box active">
        <strong>decide.toy</strong> → 解析、绑定与类型检查
        <div class="tree">已绑定的语法树</div>
      </div>
      <div class="fork">
        <div class="source">
          <span class="arrow">↓</span>
          <div class="box" :class="{ active: current === 0 }">源解释器<small>树上求值</small></div>
          <span class="line" :class="{ lit: current === 0 }"></span>
          <div class="leaf" :class="{ lit: current === 0 }">tree</div>
        </div>
        <div class="compiler">
          <span class="arrow">↓</span>
          <div class="box" :class="{ active: current !== 0 }">
            生成 SCF → 识别 my.clamp
            <small>规范化后得到 high.mlir</small>
          </div>
          <div class="duo">
            <div><span class="arrow">↓</span>
              <div class="box" :class="{ active: current === 1 }">基线版<small>保留比较</small></div>
            </div>
            <div><span class="arrow">↓</span>
              <div class="box" :class="{ active: current === 2 }">优化版<small>范围证明与改写</small></div>
            </div>
          </div>
          <div class="duo"><span class="arrow">↓</span><span class="arrow">↓</span></div>
          <div class="box stages" :class="{ active: current !== 0 }">
            <small>两版分别执行以下步骤</small>
            <div>方言转换 · 展开限幅</div>
            <div>SCF → CF · 加宿主入口</div>
            <div>LLVM 方言 → LLVM IR</div>
            <div>目标文件 + 运行库 → 链接</div>
          </div>
          <div class="duo">
            <div class="leaf" :class="{ lit: current === 1 }">base<small>装载与调用</small></div>
            <div class="leaf" :class="{ lit: current === 2 }">fast<small>装载与调用</small></div>
          </div>
        </div>
      </div>
      <div class="box active">
        <strong>核对返回值与事件</strong>
        <div class="mono">(1, 120) → 7 · [120, 99, 7]</div>
      </div>
    </div>
    <div class="result" aria-live="polite"><b>{{routes[current][0]}}</b>　{{routes[current][1]}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.diagram{text-align:center;line-height:1.5;font-size:.91rem}
.bar{justify-content:center}
.box{border:1px solid var(--vp-c-divider);border-radius:9px;padding:.5rem .32rem;background:var(--vp-c-bg)}
.active{border-color:var(--tone);box-shadow:inset 0 0 0 1px var(--tone)}
.tree,.lit{color:var(--tone);font-weight:650}
.fork,.duo{display:grid;gap:.46rem;grid-template-columns:1fr 1fr}
.fork{grid-template-columns:minmax(0,1fr) minmax(0,2.5fr)}
.source,.duo>div{display:flex;flex-direction:column}
.duo .box{flex:1}
.arrow,.leaf:after{display:block;font:600 1rem/1.42 var(--vp-font-family-mono)}
.line{margin:.35rem auto;flex:1;border-left:2px dashed var(--vp-c-divider)}
.line.lit{border-color:var(--tone)}
.leaf{padding-top:.36rem;font-weight:650}
.leaf:after{content:'↓'}
.stages div{padding:.2rem 0}
.stages div+div{border-top:1px solid var(--vp-c-divider)}
@media(max-width:520px){
  .diagram{font-size:.84rem}
  .diagram small{font-size:.75rem}
  .duo,.fork{gap:.34rem}
  .box{padding:.45rem .14rem}
  .bench .bar{gap:.32rem}
  .bench button{padding:.3rem .45rem}
}
</style>
