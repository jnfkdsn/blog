<script setup>
import '../circuits/circuit.css'
import {ref} from 'vue'
const trace=[0,1,2,3,5,0,1,5]
const d=[null,null,null,null], f=[], seen=new Set()
const rows=trace.map((q,i)=>{
  const local=d[q%4]===q, full=f.includes(q)
  d[q%4]=q
  if(full)f.splice(f.indexOf(q),1)
  f.unshift(q)
  f.splice(4)
  const label=local?'命中':!seen.has(q)?'首次':full?'冲突':'容量'
  seen.add(q)
  return {i,q,local,full,label,d:d.map(x=>x??'–'),f:[...f]}
})
const at=ref(7)
</script>
<template>
<figure class="ckt causes">
  <div class="top">选择一次访问，对照两台缓存</div>
  <div class="grid">
    <b>访问</b><b>直接映射</b><b>全相联</b><b>左侧归因</b>
    <button v-for="r in rows" :key="r.i" @click="at=r.i" :aria-pressed="at===r.i">
      <b>{{r.i+1}} · 块 {{r.q}}</b><span>{{r.local?'中':'失'}}</span><span>{{r.full?'中':'失'}}</span><span>{{r.label}}</span>
    </button>
  </div>
  <div class="answer" aria-live="polite">第 {{at+1}} 次访问后<br>依组号排列　{{rows[at].d.join('　')}}<br>从新到旧排列　{{rows[at].f.join('　')}}</div>
</figure>
</template>
<style scoped>
.causes .grid,.causes button{grid-template-columns:repeat(4,1fr);align-items:center;font-size:13px}
.causes button{display:grid;grid-column:1/-1;width:100%;padding:4px 0}
</style>
