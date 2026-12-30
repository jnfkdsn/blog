<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const split=ref(14)
const levels=computed(()=>[split.value,28-split.value].map((n,s)=>{
 const w=75968*4096+n*(30*2**20+9216)+4096*s
 return {n,w,p:Math.floor((768*2**20-w)/(16*n*4096))}
}))
const min=computed(()=>Math.min(...levels.value.map(r=>r.p)))
</script>
<template>
  <figure class="di" data-demo="LayerBudget">
<div class="choose"><button v-for="n in [13,14,15]" :key="n" :aria-pressed="split===n" @click="split=n">首级 {{n}} 层</button></div>
<div class="keys"><span>权重</span><span>KV 余量</span></div>
<div v-for="(l,i) in levels" :key="i" class="state">
<strong>第 {{i}} 级 · {{l.n}} 层</strong>
<div class="bar"><i :style="{width:l.w/2**20/768*100+'%'}"/><i class="extra" style="flex:1"/></div>
{{(l.w/2**20).toFixed(2)}} MiB 权重，每位置 {{l.n*4}} KiB<br>可容纳 {{l.p}} 页
</div>
<div class="readout" aria-live="polite">两级共同可用 {{min}} 页，至多 {{min*16}} 个位置（各页满载）。</div>
<figcaption>单个进程的假设预算为 768 MiB。页长 16，未考虑尾页浪费及请求间共享。</figcaption>
  </figure>
</template>
