<script setup>
import {computed, ref} from 'vue'
const wide = ref(false), row = ref(9)
const width = computed(() => wide.value ? 16 : 8)
const delta = computed(() => width.value - 64)
const point = computed(() => [1, 1+Math.floor((row.value-1)/width.value), 1+(row.value-1)%width.value])
</script>

<template>
  <figure class="coords">
    <div class="switch">
      <button v-for="(name,i) in ['方图　256 × 256','宽图　128 × 512']" :key="name" :aria-pressed="wide===(i===1)" @click="wide=i===1">{{ name }}</button>
    </div>
    <div class="grid" aria-hidden="true" :style="{gridTemplateColumns: 'repeat('+width+',1fr)'}">
      <span v-for="n in 64" :key="n" :class="{on:n===row}" @click="row=n">{{ n }}</span>
    </div>
    <label>视觉行 {{row}}<input type="range" min="1" max="64" v-model.number="row" aria-label="选择图中的序列行号"></label>
    <div class="out" aria-live="polite">
      <div>所选行的三轴坐标 <b>({{ point.join(', ') }})</b></div>
      <div>结束符（第 65 行）坐标 <b>{{65+delta}}</b></div>
      <div>第 67 行坐标 <b>67 − {{-delta}} = {{67+delta}}</b></div>
    </div>
    <figcaption>格内是序列下标，起始符在第 0 行。结束符和续写文字的三个坐标相等。移动滑块或点选格子，再切换形状，观察行号与坐标的对应关系。</figcaption>
  </figure>
</template>

<style scoped>
.coords {margin:1.4rem 0; padding:clamp(10px,2vw,20px); border:1px solid var(--vp-c-divider);border-radius:13px; font-size:.92rem}
.switch,.coords label{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.switch button {flex:1 0 125px;font-size:.86rem;padding:6px 2px;border:1px solid var(--vp-c-divider);border-radius:7px}
.switch button[aria-pressed=true],.grid .on{background:var(--vp-c-brand-3);color:white}
.grid {display:grid;gap:clamp(1px,.4vw,3px);margin:16px auto;max-width:480px}
.grid span {display:grid;place-items:center;background:var(--vp-c-bg-soft);border-radius:3px;cursor:pointer;height:clamp(18px,4vw,30px);line-height:1;font:clamp(10px,2.4vw,13px) var(--vp-font-family-mono)}
.grid span:hover{outline:1px solid var(--vp-c-brand-1)}
.grid span.on {background:#126a68;color:white}
.coords input {flex:1;min-width:96px;accent-color:#1a8880}
.coords :focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:3px}
.out {margin:.6em 0;padding:.7em;background:var(--vp-c-bg-soft);border-radius:8px;font-variant-numeric:tabular-nums}
.out b{white-space:nowrap}
.coords figcaption{font-size:.84rem;color:var(--vp-c-text-2);line-height:1.65}
</style>
