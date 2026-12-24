<script setup>
import { computed, ref } from 'vue'
const qFirst = ref(false), keep = ref(false), step = ref(2)
const order = computed(() => qFirst.value ? ['t','q','p','z'] : ['t','p','q','z'])
const inputs = {t:[], p:['t'], q:['t'], z:['p','q']}
const size = {t:4,p:4,q:1,z:4}
const why = computed(() => {
  const future = order.value.slice(step.value)
  const needed = keep.value ? ['z','t'] : ['z']
  const result = []
  for (const name of order.value.slice(0,step.value)) {
    const uses = future.filter(v => inputs[v].includes(name))
    if (needed.includes(name)) uses.push('返回')
    if (uses.length) result.push({name, uses, n:size[name]})
  }
  return result
})
const total = computed(() => why.value.reduce((n,row) => n + row.n, 0))
</script>

<template>
  <figure class="live">
    <div class="options">
      <label><input v-model="qFirst" type="checkbox"> 先求和 q</label>
      <label><input v-model="keep" type="checkbox"> 同时返回 t</label>
    </div>
    <p>点选刚算完的值，查看此时还要保留什么。</p>
    <div class="steps" role="group" aria-label="执行到哪一步">
      <button v-for="(name,i) of order" :key="name" :class="{past:i<step}"
        :aria-pressed="step===i+1" :aria-label="'停在 '+name+' 后面'" @click="step=i+1">
        {{name}}
      </button>
      <span>返回</span>
    </div>
    <div aria-live="polite">
      <div class="sum">算完 {{order[step-1]}}，保留 <b>{{total}}</b> 个数</div>
      <div v-for="row of why" :key="row.name" class="line">
        <b>{{row.name}}</b>
        <div class="boxes"><i v-for="k in row.n" :key="k"></i></div>
        <div>还要交给 {{row.uses.join('、')}}</div>
      </div>
    </div>
    <figcaption>一格代表一个数。只统计 t、p、q、z，返回尚未执行。</figcaption>
  </figure>
</template>

<style scoped>
.live { --ink:#136967; --tint:#cbede5; background:var(--vp-c-bg-soft); border:1px solid var(--vp-c-divider); border-radius:14px; padding:14px 9px; text-align:center; margin:22px 0; font-size:15px }
:global(.dark .live) { --ink:#8fe3d5; --tint:#15463f }
.options, .steps, .boxes, label { display:flex; align-items:center; gap:6px }
.options,.steps { justify-content:center; flex-wrap:wrap; column-gap:14px }
input { appearance:auto; width:16px; height:16px; accent-color:var(--ink) }
label { cursor:pointer; min-height:36px }
.live p, figcaption { color:var(--vp-c-text-2); font-size:13px; line-height:1.65; margin:8px 0 }
.steps button { position:relative; min-width:39px; height:40px; border:1px solid var(--vp-c-divider); background:var(--vp-c-bg); border-radius:6px; font-weight:600 }
.steps button.past { background:var(--tint); color:var(--ink) }
button[aria-pressed=true]::after { content:''; position:absolute; top:-4px; bottom:-4px; right:-9px; border-right:3px solid var(--ink) }
button:focus-visible { outline:2px solid var(--vp-c-brand-1) }
.sum { margin:16px 0 8px }
.sum b, .line b { color:var(--ink); font-size:18px }
.line { margin:4px auto; max-width:370px; display:grid; grid-template-columns:24px 80px 1fr; align-items:center; gap:8px; padding:5px; text-align:left; background:var(--vp-c-bg); border-radius:6px }
.boxes { gap:3px }
.boxes i { background:var(--ink); width:16px; height:16px; border-radius:3px }
@media(max-width:390px) { .steps,.options {column-gap:10px} .steps button {min-width:35px} button[aria-pressed=true]::after {right:-7px} .line {font-size:13px;gap:4px} }
</style>
