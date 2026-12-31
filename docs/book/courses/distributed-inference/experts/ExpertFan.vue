<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["全部请求","只看 B","只看 A"]
const rows=[['A',0,0,4],['B',0,4,5],['C',1,1,4],['D',1,2,5]]
const visible=computed(()=>pick.value?[rows[2-pick.value]]:rows)
const tasks=computed(()=>[0,1,2].map(r=>{
  const ids=visible.value.flatMap(([name,src,...es])=>es.filter(e=>Math.floor(e/2)===r).map(e=>[name,e,src]))
  return {ids,lines:[...new Set(ids.map(x=>x[0]))]}
}))
const total=computed(()=>tasks.value.reduce((s,t)=>s+t.lines.length,0))
</script>

<template>
  <figure class="di cp ep" data-demo="ExpertFan">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">来源 · 每项标出请求与专家</div>
    <div class="cells" style="--n:2">
      <div v-for="[name,s,u,v] in visible" :key="name">秩 {{s}} · {{name}} → {{u}}、{{v}}</div>
    </div>
    <div class="note">目的秩 · 共享行在上，展开后的任务在下</div>
    <div class="cells">
      <div v-for="(x,r) in tasks" :key="r" :class="{on:x.lines.length}">
        秩 {{r}}<br><strong>{{x.lines.join(' ')||'—'}}</strong>
        <div class="bar"><i :style="{width: x.ids.length*20+'%'}"></i></div>
        <div v-for="[name,e,s] in x.ids" :key="name+e">{{name}} → {{e}}{{s===r?' *':''}}</div>
      </div>
    </div>
    <div class="readout" aria-live="polite">{{visible.length*2}} 项计算，{{total}} 份输入。{{pick===1?'B 在同一秩上展开两项。':pick===2?'A 的两项由不同进程执行。':'秩 2 没有发起请求，却收到四行。'}}</div>
    <figcaption>星号表示就地计算。这里的输入份数包括本地，条长表示各秩展开后的任务数，满格为 5 项。</figcaption>
  </figure>
</template>
