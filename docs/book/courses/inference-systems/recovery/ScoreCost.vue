<script setup>
import {computed, ref} from 'vue'
import './trace.css'
const rule=ref(1), pick=ref(8)
const limits = computed(()=>rule.value===2?[2,7]:rule.value===1?[3,7]:[3,8])
const rows=computed(()=>Array.from({length:8},(_,i)=>{
  const s=i+1
  const [a,b]=limits.value.map(t=>s<=t?s:0)
  return {s,a,b,short:3-a,long:11*(8-b),cost:3-a+11*(8-b)}
}))
const best=computed(()=>Math.min(...rows.value.map(r=>r.cost)))
const sel=computed(()=>rows.value[pick.value-1])
</script>
<template>
<figure class="restore-fig score">
  <strong>十二条请求，共用一份额外快照</strong>
  <div class="opts" role="group" aria-label="输出要求">
    <button v-for="(r,i) in ['只需状态','长请求重算末行','全部重算末行']" :key="r" :aria-pressed="rule===i" @click="rule=i">{{r}}</button>
  </div>
  <div>保存位置　　　　总重放量</div>
  <button v-for="row in rows" :key="row.s" class="bar" :aria-label="'位置 '+row.s+'，重放 '+row.cost+' 项'" :aria-pressed="pick===row.s" @click="pick=row.s">
    <b>{{row.s}}</b><span><i :style="{width:row.short*100/91+'%'}"></i><i :style="{width:row.long*100/91+'%'}"></i></span>
    <b>{{row.cost===best?'最优 ':''}}{{row.cost}}</b>
  </button>
  <div class="note" aria-live="polite">
    快照保存在位置 {{pick}}。短请求从 {{sel.a}} 开始，长请求从 {{sel.b}} 开始。<br>
    (3 − {{sel.a}}) + 11 × (8 − {{sel.b}}) = {{sel.cost}}。
  </div>
  <figcaption>点一行展开计算。橙色为一条短请求，绿色为十一条长请求。要求重算末行时，恰在末行的快照不能作为起点。</figcaption>
</figure>
</template>
<style scoped>
.score .bar {display:grid;grid-template-columns:1.2rem 1fr 4rem;width:100%;align-items:center;gap:.35rem;margin:.22rem 0;text-align:right}
.bar span{display:flex}
.bar b:first-child{text-align:left}
.bar i{height:.78rem;background:var(--sand)}
.bar i+i{background:var(--sea)}
</style>
