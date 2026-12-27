<script setup>
import { ref, computed } from 'vue'
const focus = ref(0)
const nodes = [
  ['块和边','DeadCodeAnalysis','分支能走向哪些块？','常量状态变化后，重看条件分支。若新边变为可执行，通知后继块。'],
  ['条件值','SparseConstantPropagation','条件有唯一的布尔值吗？','后继块收到实参后，重新合并可执行来源的常量。新的常量又能帮助判断下一处分支。'],
  ['整数值','Forward','所有来源都能被 16 整除吗？','同一条新边也会唤起整除性分析。它按自己的规则合并值，并不将答案送回常量分析。']
]
const row=computed(()=>nodes[focus.value])
</script>

<template>
  <section class="bench">
    <div class="bar"><button v-for="(n,i) in nodes" :key="n[0]" :aria-pressed="focus===i" @click="focus=i">{{n[0]}}</button></div>
    <div class="links mono">
      <div :class="{active:focus===1}">常量传播</div>
      <div>条件的常量信息 ↓　↑ 新的可执行边</div>
      <div :class="{active:focus===0}">控制流可执行性</div>
      <div>新的可执行边 ↓</div>
      <div :class="{active:focus===2}">整除性分析</div>
    </div>
    <div class="result" aria-live="polite"><b>{{row[1]}}</b><br>{{row[2]}}<br>{{row[3]}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.links { text-align:center }
.links div:nth-child(odd){padding:.45rem;border:1px solid var(--vp-c-divider);border-radius:.45rem; background:var(--vp-c-bg)}
.links div:nth-child(even){padding:.3rem}
.links div.active {color:var(--tone); border-color:var(--tone);font-weight:bold}
</style>
