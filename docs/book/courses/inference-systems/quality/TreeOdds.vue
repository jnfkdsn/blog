<script setup>
import { ref,computed } from 'vue'
import '../recovery/trace.css'
// quality/search.py, from *all* leaves of the fixed high-temperature tree.
const p=0.06533039082553396, a=0.31626302497166364
const n=ref(8), check=ref(false)
const hit=i=>1-(1-p)**i
const score=i=>(1-a)**i-(1-a-p)**i
const win=i=>check.value?hit(i):score(i)
const x=i=>38+(i-1)*251/15, y=v=>172-214*v
const steps=Array.from({length:16},(_,i)=>i+1)
const line=f=>steps.map(i=>[x(i),y(f(i))].join(',')).join(' ')
const pct=v=>(100*v).toFixed(2)+'%'
const delta=computed(()=>100*(win(n.value+1)-win(n.value)))
</script>

<template>
  <figure class="restore-fig">
    <strong>44 × 59 · 固定分数表，独立采样</strong>
    <div class="opts">
      <button @click="check=false" :aria-pressed="!check">只比概率</button>
      <button @click="check=true" :aria-pressed="check">先验算模 9</button>
    </div>
    <div class="cells legend"><span class="teal">出现 {{pct(hit(n))}}</span><span class="gold">选中 {{pct(win(n))}}</span></div>
    <svg viewBox="0 0 310 201" role="img" :aria-label="check?'验算后两条曲线重合':'覆盖率持续上升，按概率选中的机会在第二次达到最高'">
      <g v-for="v in [0,.2,.4,.6]" :key="v">
        <text x="32" :y="y(v)+4" text-anchor="end">{{100*v}}%</text>
        <line x1="37" x2="295" :y1="y(v)" :y2="y(v)" stroke="currentColor" opacity=".2"/>
      </g>
      <g v-for="i in [1,2,4,8,12,16]" :key="i">
        <text :x="x(i)" y="191" text-anchor="middle">{{i}}</text>
      </g>
      <line :x1="x(n)" :x2="x(n)" y1="18" y2="172" stroke="currentColor" opacity=".55"/>
      <polyline :points="line(hit)" stroke="var(--sea)" stroke-width="3" fill="none"/>
      <polyline :points="line(win)" stroke="var(--sand)" stroke-width="2.5" stroke-dasharray="5 4" fill="none"/>
      <circle :cx="x(n)" :cy="y(hit(n))" r="5.6" fill="var(--sea)"/>
      <circle :cx="x(n)" :cy="y(win(n))" r="3.6" fill="var(--sand)"/>
    </svg>
    <label>独立采样 {{n}} 次<input type="range" min="1" max="16" v-model.number="n"></label>
    <div class="note" aria-live="polite">再抽一次，选中率{{delta>=0?'增加':'减少'}} {{Math.abs(delta).toFixed(2)}} 个百分点。</div>
    <figcaption>实线为至少出现一次 2596 的概率，虚线为最终交付它的概率。{{check?'验算后两条曲线重合。':'按路径概率选，出现任何一份 2616 都会让 2596 落选。'}}横轴为抽样次数。</figcaption>
  </figure>
</template>
<style scoped>
text{fill:currentColor;font:12px var(--vp-font-family-base)}
.legend{font-size:.86rem}
</style>
