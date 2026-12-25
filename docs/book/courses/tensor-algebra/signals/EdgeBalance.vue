<script setup>
import {computed,ref} from 'vue'
import '../unit.css'
const flip=ref(false), removed=ref(false), x=[1,4,2,7]
const selected=ref(0)
const active=computed(()=>model.value.rows[selected.value])
const paths=computed(()=>[
 flip.value?'M87 57Q60 19 32 57':'M32 57Q60 19 87 57',
 'M87 83Q60 121 32 83','M115 70H160','M171 55C142 8 215 8 187 55'
])
const labels=[[60,28],[60,122],[137,59],[207,33]]
const model=computed(()=>{
 const y=[0,0,0,0]
 const rows=[flip.value?[1,0,2]:[0,1,2],[1,0,1],[1,2,removed.value?0:3],[2,2,4]].map(([s,t,w])=>{
   const d=x[t]-x[s], z=w*d
   y[s]-=z
   y[t]+=z
   return {s,t,w,d,z}
 })
 return {rows,y,energy:rows.reduce((sum,r)=>sum+r.d*r.z,0)}
})
</script>
<template>
 <figure class="ta-figure">
  <figcaption>顶点值固定。追踪 a 的方向和 c 的权重</figcaption>
  <div class="ta-bar">
   <button @click="flip=!flip;selected=0" :aria-pressed="flip">反转 a</button>
   <button @click="removed=!removed;selected=2" :aria-pressed="removed">c 权重置零</button>
  </div>
  <svg viewBox="0 0 276 131" role="img" :aria-label="'顶点 3 孤立。'+model.rows.map((e,n)=>'边 '+'abcd'[n]+' 从 '+e.s+' 到 '+e.t+' 权重 '+e.w).join('。')">
   <defs>
    <marker v-for="i in 2" :id="'balance-head-'+i" :key="i" viewBox="0 0 8 8" refX="7" refY="4"
      markerWidth="6" markerHeight="6" orient="auto">
     <path d="M0 0L8 4L0 8Z" :fill="i===2?'var(--ta-warm)':'var(--vp-c-text-2)'"/>
    </marker>
   </defs>
   <g v-for="(d,n) in paths" :key="n" :class="{'active':selected===n}">
    <path :d="d" fill="none" :stroke-dasharray="n===2&&removed?'4 3':undefined"
       stroke="currentColor" :stroke-width="selected===n?2.6:1.7" :marker-end="'url(#balance-head-'+(selected===n?2:1)+')'"/>
    <text :x="labels[n][0]" :y="labels[n][1]" fill="currentColor">{{'abcd'[n]}}</text>
   </g>
   <g v-for="(cx,i) in [21,98,178,254]" :key="i" :transform="'translate('+cx+',70)'">
    <circle r="16" fill="var(--ta-active)" stroke="var(--ta-accent)"/>
    <text y="5" fill="var(--ta-ink)">{{i}}</text>
   </g>
  </svg>
  <div class="ta-grid" style="--n:4">
   <div v-for="(v,i) in x" :key="i" class="ta-cell" :class="i<2 || (i===2&&!removed)?'ta-hit':''">
    <small>点 {{i}}</small><b>{{v}}</b>
   </div>
  </div>
  <div class="links head"><span>边</span><span>差分</span><span>权重</span><span>加权后</span></div>
  <div v-for="(e,n) in model.rows" :key="n" class="links" :class="{'ta-alt':(n===0&&flip)||(n===2&&removed)}">
    <button @click="selected=n" :aria-pressed="selected===n">{{'abcd'[n]}} · {{e.s}}→{{e.t}}</button><span>{{e.d}}</span><span>{{e.w}}</span><b>{{e.z}}</b>
  </div>
  <div class="ta-note" aria-live="polite">
    <div>选边 {{'abcd'[selected]}}　差分 {{x[active.t]}} − {{x[active.s]}} = {{active.d}}，加权后为 {{active.z}}。</div>
    <div>起点 {{active.s}} 加 {{-active.z}}，终点 {{active.t}} 加 {{active.z}}。{{active.s===active.t?'两个端点是同一个顶点。':''}}</div>
    顶点合计　{{model.y.join('，')}}<br/>加权平方和　{{model.energy}}<br/>
    {{removed?'正权边只连通 0 与 1。2、3 各自独立。':'正权边将 0、1、2 连成一组。3 单独一组。'}}
  </div>
 </figure>
</template>
<style scoped>
.links{display:grid;grid-template-columns:1.3fr .8fr .8fr 1fr;text-align:center;padding:5px 0;border-radius:5px}
svg{width:100%;display:block;max-width:400px;margin:0 auto;text-anchor:middle;font-size:16px;color:var(--vp-c-text-2)}
.active{color:var(--ta-warm);font-weight:700}
.links{align-items:center}
.links button{padding:2px}
.links.head{margin-top:9px;color:var(--vp-c-text-2);font-size:12px}
</style>
