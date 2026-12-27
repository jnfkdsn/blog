<script setup>
import { computed, ref } from 'vue'
const mode=ref(1)
const delta=ref(2)
const yes=computed(()=>mode.value!==2)
</script>

<template>
<section class="bench" aria-label="作用域可执行的两条路径">
  <div class="bar"><button v-for="(s,i) in ['无条件','条件为真','条件为假']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
  <div class="bar">区域内加数 <button v-for="v in [2,0]" :key="v" :aria-pressed="delta===v" @click="delta=v">{{v}}</button></div>
  <div class="track">
    <b>输入 5</b>
    <div><div :class="{on:yes}">进入区域 · v = 5<br>调用 outside(5)<br>yield {{5+delta}}</div>
    <div :class="{on:!yes}">跳过区域 · 传回 5</div></div>
    <b>结果 {{yes ? 5+delta:5}}</b>
  </div>
  <div aria-live="polite" class="result">{{yes?'输入 → 入口参数 → 区域出口 → 结果':'输入 → 结果'}}　调用记录 {{yes?'[5]':'[]'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.track{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:.55rem;align-items:center;text-align:center}
.track div>div{border:1px dashed var(--vp-c-divider);border-radius:8px;margin:.5rem 0;padding:.5rem;color:var(--vp-c-text-2)}
.track div>.on{color:var(--tone);border:2px solid currentColor;background:var(--vp-c-bg)}
@media(max-width:430px){.track{grid-template-columns:1fr}}
</style>
