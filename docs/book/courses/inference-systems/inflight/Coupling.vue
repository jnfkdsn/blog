<script setup>
import {ref,computed} from 'vue'
import '../recovery/trace.css'
const u=ref(25), swap=ref(false)
const rows=computed(()=>[[2,4,4],[3,4,3]].map(p=>(swap.value?[0,2,1]:[0,1,2]).flatMap(i=>Array(p[i]).fill(i))))
const at=computed(()=>Math.floor(u.value/10))
</script>
<template>
<figure class="restore-fig">
  <strong>共用随机数时，在哪些区间选出不同编号</strong>
  <div class="opts"><button :aria-pressed="!swap" @click="swap=false">顺序 0、1、2</button><button :aria-pressed="swap" @click="swap=true">顺序 0、2、1</button></div>
  <label>均匀数 u = {{(u/100).toFixed(2)}}<input v-model.number="u" type="range" min="0" max="99"></label>
  <div v-for="(r,k) in rows" :key="k" class="cells">
    <b>{{k?'q':'p'}}</b><span v-for="(i,j) in r" :key="j" :class="[['teal','gold','blue'][i],{focus:j===at}]">{{i}}</span>
  </div>
  <div class="note" aria-live="polite">p 选 {{rows[0][at]}}，q 选 {{rows[1][at]}}。十个等宽区间有 {{rows[0].filter((x,i)=>rows[1][i]!==x).length}} 个分歧。TV 始终为 0.1。</div>
  <figcaption>每列占 0.1，左端包括 0。交换词表顺序，两行都重新排列，各编号概率不变。</figcaption>
</figure>
</template>
<style scoped>.cells .focus{outline:2px solid var(--vp-c-text-1);font-weight:bold}</style>
