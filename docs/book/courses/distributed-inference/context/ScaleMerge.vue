<script setup>
import "./context.css"
import { ref, computed } from "vue"
const i=ref(0)
const a=computed(()=>i.value===2?1/3:1), b=computed(()=>i.value===1?1/3:1)
const w=computed(()=>a.value/(a.value+3*b.value))
</script>

<template>
  <figure class="di cp" data-demo="ScaleMerge">
    <div class="choose"><button v-for="(s,j) in ['同分','A 高 ln 3','B 高 ln 3']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="pair"><div>A · 1 项 · 值 2<br>重标系数 {{a===1?'1':'1/3'}}<br>分母 {{a.toFixed(3)}}<br>分子 {{(2*a).toFixed(3)}}</div><div>B · 3 项 · 值 8<br>重标系数 {{b===1?'1':'1/3'}}<br>分母 {{3*b}}<br>分子 {{24*b}}</div></div>
    <div class="wide"><b>A 占 {{(100*w).toFixed(0)}}%</b><b>B 占 {{(100-100*w).toFixed(0)}}%</b></div>
    <div class="bar"><i :style="{width:(100*w)+'%'}"></i><i class="extra" :style="{width:(100-100*w)+'%'}"></i></div>
    <div class="readout" aria-live="polite">合并后 ({{(2*a+24*b).toFixed(3)}}) / ({{(a+3*b).toFixed(3)}}) ≈ <b>{{(8-6*w).toFixed(3)}}</b></div>
    <figcaption>起始分数均为 1000。改变一片的全部分数，局部平均仍为 2 和 8。</figcaption>
  </figure>
</template>
