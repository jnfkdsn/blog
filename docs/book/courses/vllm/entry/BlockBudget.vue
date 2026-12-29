<script setup>
import { ref, computed } from 'vue'
import './entry.css'
const delta = ref(0)
const budget = computed(()=>1567097344/1048576+delta.value)
const groups = computed(()=>Math.floor(budget.value/56))
const blocks = computed(()=>Math.min(882,groups.value*32))
const physical = computed(()=>groups.value*56)
</script>

<template>
  <figure class="ve" aria-label="改变预热后的可用预算，观察物理映射与可分配块数的阶梯">
    <div class="controls">
      <button v-for="n in [-39,0,17,18]" :key="n" type="button" :aria-pressed="delta===n" @click="delta=n">{{ n===0?'实测预算':(n>0?'+':'')+n+' MiB' }}</button>
    </div>
    <label>假设变化 <b class="focus">{{ delta>0?'+':'' }}{{ delta }} MiB</b>
      <input v-model.number="delta" type="range" min="-65" max="60" step="1">
    </label>
    <div aria-live="polite">
      <div>可用 {{ budget.toFixed(3) }} MiB，按内容可放 {{ Math.floor(budget/1.75) }} 块</div>
      <div class="dim">只放大最后一组 56 MiB 的进度</div>
      <div class="bar"><div :style="{width:100*(budget-physical)/56+'%'}"></div></div>
      <div class="foot"><span>{{ physical }} MiB</span><span>下一档 {{ physical+56 }} MiB</span></div>
      <div class="pair">
        <div class="box">每段 {{ groups }} 个物理粒度<br><b class="focus">共映射 {{ blocks }} 块</b></div>
        <div class="box">留出 1 个空块<br><b class="label">可分配 {{ blocks-1 }} 块</b></div>
      </div>
    </div>
    <figcaption>距离再增加 {{ Math.min(32,882-blocks) }} 块还差 {{ (physical+56-budget).toFixed(3) }} MiB 的物理预算。固定最初保留的 882 块上限，改变的是预热后的可用量。滑动结果为复算。</figcaption>
  </figure>
</template>

<style scoped>
.bar { background:var(--panel); height:16px; border:1px solid var(--edge); border-radius:4px; overflow:hidden; margin:8px 0 3px; }
.bar div { background:var(--teal); height:100%; }
.foot { display:flex; justify-content:space-between; font-size:13px; margin-bottom:12px; }
</style>
