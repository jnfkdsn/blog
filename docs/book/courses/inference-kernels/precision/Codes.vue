<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const w=[0.25,-0.5,0.75,1.75,-2,3,-4,14]
const size=ref(8),mode=ref(0)
const rows=computed(()=>w.map((v,i)=>{
 const s=size.value===8||i>=4?2:0.25
 const q=Math.sign(v)*Math.round(Math.abs(v)/s)
 return {v,s,q,hat:q*s,x:mode.value===0?1:(i<4?8:1)}
}))
const dot=k=>rows.value.reduce((a,p)=>a+p[k]*p.x,0)
</script>
<template>
<figure class="ker pr-codes">
 <div class="panel">
  <div class="top">同一行权重上的两个点积<span class="label">对称 INT4 · 除以 7</span></div>
  <div class="options"><button v-for="g in [8,4]" :key="g" @click="size=g" :aria-pressed="size===g">{{ g }} 项一组</button></div>
  <div class="options"><button v-for="(m,i) in ['输入均为 1','前四项输入改为 8']" :key="i" @click="mode=i" :aria-pressed="mode===i">{{ m }}</button></div>
  <div class="cells"><div v-for="(p,i) in rows" :key="i" :class="{fine:p.s<2}"><b>{{ p.v }}</b><small>步长 {{ p.s }}</small><div>↓</div><b>{{ p.hat }}</b></div></div>
  <div class="answer" aria-live="polite">原点积 {{ dot("v") }}，还原后的点积 {{ dot("hat") }}，绝对误差 {{ Math.abs(dot("v")-dot("hat")) }}。</div>
 </div>
 <figcaption>每格从上到下为原权重、组步长和还原值。保留同一套权重改变输入，可以单独观察误差怎样进入点积。</figcaption>
</figure>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px}.cells>div{text-align:center;background:var(--warm);padding:6px 0;border-radius:6px}.cells .fine{background:var(--tile)}.cells small{display:block;font-size:11px}@media(min-width:1180px){.cells{grid-template-columns:repeat(8,minmax(0,1fr))}}
</style>
