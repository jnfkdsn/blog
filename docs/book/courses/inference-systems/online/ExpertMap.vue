<script setup>
import {computed, ref} from 'vue'
import '../performance/panels.css'
import trace from '../../../../../examples/inference-systems/results/online/routes.json'
const source=ref('code'), width=ref(16), target=ref(114)
const rows=computed(()=>trace.requests[source.value].routes)
const counts=computed(()=>{
  const groups=[]
  for(let i=0;i<rows.value.length;i+=width.value){
    const hist=Array(trace.experts).fill(0)
    for(const ids of rows.value.slice(i,i+width.value)) for(const id of ids) hist[id]++
    groups.push(hist)
  }
  return groups
})
const union=computed(()=>new Set(rows.value.flat()).size)
const visits=computed(()=>counts.value.reduce((v,h)=>v+h.filter(Boolean).length,0))
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(n,k) in {code:'代码 · 48 项',story:'短文 · 68 项'}" :key="k" :aria-pressed="source===k" @click="source=k">{{n}}</button>
      </div>
      <div class="opts">
        <button v-for="n in [8,16,32,128]" :key="n" :aria-pressed="width===n" @click="width=n">{{n===128?'整段':n+' 项一块'}}</button>
      </div>
      <div class="line"><b>{{rows.length*trace.k}} 次分派</b><output aria-live="polite">{{visits}} 组 · {{union}} 位专家 · 重复 {{visits-union}} 组</output></div>
      <label>追踪专家 {{target}}，各块分别收到 {{counts.map(h=>h[target]).join('、')}} 行
        <input type="range" min="0" max="127" v-model.number="target">
      </label>
      <div v-for="(h,i) in counts" :key="i" class="strip">
        <b>{{i+1}}</b>
        <span class="matrix">
          <span v-for="(v,e) in h" :key="e" :class="{focus:e===target}" :title="'专家 '+e+' 收到 '+v+' 行'"
             :style="{background:v?'var(--vp-c-brand-1)':'var(--vp-c-divider)',opacity:e===target?1:v?Math.min(1,.4+v/12):.65}"></span>
        </span>
        <span>{{h.filter(Boolean).length}} 组</span>
      </div>
    </div>
    <figcaption>每条横带是一块输入，从左到右对应 0–127 号专家。颜色越深表示分到的行越多，竖线标出选中的专家。换块长只重分已有路由。</figcaption>
  </figure>
</template>
<style scoped>
.strip{display:grid;grid-template-columns:14px minmax(0,1fr) 48px;gap:6px;align-items:center;margin:7px 0;font-size:12px}
.matrix{display:grid;grid-template-columns:repeat(128,1fr);height:20px}
.focus{outline:2px solid var(--vp-c-text-1);z-index:1}
</style>
