<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const split=ref(false)
const data=computed(()=>[0,1,2,3,4,5,6,7].map(i=>[Number(i===0),Number(i===Number(split.value))]))
</script>
<template>
  <figure class="di" data-demo="TailPair">
<div class="choose"><button v-for="(s,i) in ['同轮变慢','错开一轮']" :key="s" :aria-pressed="split===!!i" @click="split=!!i">{{s}}</button></div>
<template v-for="(s,j) in ['秩 0','秩 1','组就绪']" :key="s">
<div class="legend">{{s}} · 前 8 轮，单位 ms</div><div class="ticks"><span v-for="(v,i) in data" :key="i" :class="{bad:j===2?Math.max(...v):v[j]}">{{1+8*(j===2?Math.max(...v):v[j])}}</span></div>
</template>
<div class="readout" aria-live="polite">组平均 {{split?'1.16':'1.08'}} ms，组 P99 为 {{split?9:1}} ms。两人合计每轮平均等 {{split?'0.16':'0'}} ms。</div>
<figcaption>其余 92 轮都为 1 ms。将 100 个组就绪时刻排序，取第 99 项，未插值。</figcaption>
  </figure>
</template>
