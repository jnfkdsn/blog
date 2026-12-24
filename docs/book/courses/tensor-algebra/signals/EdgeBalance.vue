<script setup>
import {computed,ref} from 'vue'
import '../unit.css'
const flip=ref(false), removed=ref(false), x=[1,4,2,7]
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
   <button @click="flip=!flip" :aria-pressed="flip">反转 a</button>
   <button @click="removed=!removed" :aria-pressed="removed">c 权重置零</button>
  </div>
  <div class="ta-grid" style="--n:4">
   <div v-for="(v,i) in x" :key="i" class="ta-cell" :class="i<2 || (i===2&&!removed)?'ta-hit':''">
    <small>点 {{i}}</small><b>{{v}}</b>
   </div>
  </div>
  <div class="links"><span>边</span><span>差分</span><span>权重</span><span>加权后</span></div>
  <div v-for="(e,n) in model.rows" :key="n" class="links" :class="{'ta-alt':(n===0&&flip)||(n===2&&removed)}">
    <span>{{'abcd'[n]}} · {{e.s}}→{{e.t}}</span><span>{{e.d}}</span><span>{{e.w}}</span><b>{{e.z}}</b>
  </div>
  <div class="ta-note" aria-live="polite">顶点合计　{{model.y.join('，')}}<br/>加权平方和　{{model.energy}}<br/>
    {{removed?'正权边只连通 0 与 1。2、3 各自独立。':'正权边将 0、1、2 连成一组。3 单独一组。'}}
  </div>
 </figure>
</template>
<style scoped>
.links{display:grid;grid-template-columns:1.3fr .8fr .8fr 1fr;text-align:center;padding:5px 0;border-radius:5px}
.links:nth-child(4){margin-top:9px;color:var(--vp-c-text-2);font-size:12px}
</style>
