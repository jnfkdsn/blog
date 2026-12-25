<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
import source from '../../../../../examples/inference-systems/results/speculation/proposers.json'
const at=ref(1)
const choices=['颜色列表','山谷描写','代码补全','数列']
function policy(list){
  const e=list.map(([,x])=>Math.exp(x-list[0][1]))
  const total=e.reduce((a,b)=>a+b)
  return new Map(list.map(([id],i)=>[id,e[i]/total]))
}
const scores=computed(()=>source.rows[at.value].scores)
const rows=computed(()=>{
  const p=policy(scores.value.full)
  return [['small','0.6B'],['14','第 14 层'],['24','第 24 层']].map(([k,name])=>{
    const q=policy(scores.value[k])
    const overlap=[...q].reduce((v,[id,x])=>v+Math.min(x,p.get(id)||0),0)
    const top=scores.value[k][0][0]
    return { name,top,overlap,single:p.get(top)||0 }
  })
})
</script>

<template>
  <figure class="restore-fig">
    <div class="opts"><button v-for="(t,i) in choices" :key="i" :aria-pressed="at===i" @click="at=i">{{t}}</button></div>
    <div>目标首选 {{scores.full[0][0]}} · 两边均保留八项</div>
    <div v-for="r in rows" :key="r.name" class="detail">
      <b>{{r.name}}　首选 {{r.top}}</b>
      <div class="scale" v-for="(x,j) in [r.overlap,r.single]" :key="j">
        <span>{{j?'只给首选':'概率采样'}}</span>
        <div class="rail"><i :style="{width:x*100+'%',background:j?'var(--sand)':'var(--sea)'}"/></div>
        <span>{{(100*x).toFixed(2)}}%</span>
      </div>
    </div>
    <figcaption>单个位置的理论接受率。青色按八项提议分布校正，棕色只给出第一名。两个验证器的目标都是同一份随机分布。</figcaption>
  </figure>
</template>

<style scoped>
.detail{margin-top:.8rem}.scale{display:grid;grid-template-columns:4.4em 1fr 4.8em;align-items:center;gap:.28rem}
.rail{background:var(--vp-c-divider);border-radius:3px;overflow:hidden}i{height:11px;display:block}.scale span:last-child{text-align:right}
</style>
