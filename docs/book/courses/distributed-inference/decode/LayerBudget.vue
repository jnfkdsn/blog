<script setup>
import "./decode.css"
import { computed, ref } from "vue"

const mib = 2**20
const layer = 30*mib + 9216
const page = 16*4096
const split = ref(14)
const target = ref(58)
const left = ref(768)
const levels = computed(() => [split.value,28-split.value].map((n,s) => {
  const budget = (s ? 1536-left.value : left.value) * mib
  const fixed = 75968*4096 + 4096*s
  const weights = fixed + n*layer
  const limit = Math.floor((budget-fixed)/(layer+target.value*page))
  const pages = Math.floor((budget-weights)/(n*page))
  return {n,weights,budget,limit,pages}
}))
const common = computed(()=>Math.min(...levels.value.map(r=>r.pages)))
const interval = computed(()=>{
  const l = Math.max(1,28-levels.value[1].limit)
  const h = Math.min(27,levels.value[0].limit)
  return l > h ? '无可行切点' : '首级可选 '+(l===h ? l : l+'–'+h)+' 层'
})
</script>
<template>
  <figure class="di" data-demo="LayerBudget">
    <div class="legend">首级 / 末级的每秩预算（MiB）</div>
    <div class="choose budgets">
      <button v-for="m in [768,734,733]" :key="m" :aria-pressed="left===m" @click="left=m">{{m}} / {{1536-m}}</button>
    </div>
    <label>目标 {{target}} 页<input v-model.number="target" type="range" min="1" max="64" aria-label="目标页数"></label>
    <div class="choose splits">
      <button v-for="n in [12,13,14,15]" :key="n" :aria-pressed="split===n" @click="split=n">首级 {{n}} 层</button>
    </div>
    <div class="keys"><span>权重</span><span>KV 余量</span></div>
    <div v-for="(r,i) in levels" :key="i" class="state">
      <strong>{{i ? "末级" : "首级"}} {{r.n}} 层</strong> · 最多 {{r.limit}} 层
      <div class="bar"><i :style="{width:Math.min(100,r.weights/r.budget*100)+'%'}"/><i class="extra" style="flex:1"/></div>
      权重 {{(r.weights/mib).toFixed(2)}} MiB · 每位置 {{r.n*4}} KiB<br>
      <span v-if="r.pages<0" class="bad">权重超预算 {{(r.weights-r.budget).toLocaleString('en-US')}} 字节</span>
      <span v-else>可放 {{r.pages}} 页 · {{r.pages>=target?'余':'缺'}} <span class="amount">{{Math.abs(r.budget-r.weights-r.n*page*target).toLocaleString('en-US')}} B</span></span>
    </div>
    <div class="readout" aria-live="polite">
      {{common<0?'当前切点放不下权重':'当前切点共同可用 '+common+' 页'}}。<br>
      要留 {{target}} 页，{{interval}}。
    </div>
    <figcaption>页长 16。每级按目标页数计算多余或欠缺的字节。条长以各级预算为准。下方结论覆盖全部 27 种切法。</figcaption>
  </figure>
</template>
<style scoped>
.di .amount {white-space:nowrap}
.di .budgets,.di .splits {display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
.di .splits {grid-template-columns:repeat(4,minmax(0,1fr))}
.di .choose button {padding:6px 1px}
@container (max-width:360px) {
  .di .budgets button {font-size:13px}
  .di .splits {grid-template-columns:repeat(2,minmax(0,1fr))}
  .di .state {font-size:14px}
}
</style>
