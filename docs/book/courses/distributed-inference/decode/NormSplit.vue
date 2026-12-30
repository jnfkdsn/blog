<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const cut=ref(2)
const xs=[1,3,5,7]
const stat=a=>{const n=a.length, m=a.reduce((x,y)=>x+y,0)/n;return {n,m,s:a.reduce((x,y)=>x+(y-m)**2,0)}}
const parts=computed(()=>[stat(xs.slice(0,cut.value)),stat(xs.slice(cut.value))])
const inside=computed(()=>parts.value[0].s+parts.value[1].s)
</script>
<template>
  <figure class="di" data-demo="NormSplit">
<div class="choose"><button v-for="k in [1,2,3]" :key="k" :aria-pressed="cut===k" @click="cut=k">左侧 {{k}} 项</button></div>
<div class="pair"><div v-for="(s,j) in parts" :key="j">{{(j?xs.slice(cut):xs.slice(0,cut)).join('、')}}<br>均值 {{s.m}}<br>离均差平方和 {{s.s}}</div></div>
<div class="keys"><span>段内 {{inside}}</span><span>段间 {{20-inside}}</span></div>
<div class="bar"><i :style="{width:inside*5+'%'}"/><i class="extra" :style="{width:(20-inside)*5+'%'}"/></div>
<div class="readout" aria-live="polite">只按项数加权局部方差得到 {{inside/4}}。计入段间差异，方差恒为 5。</div>
<figcaption>改变左右两段的维数。每段先用自己的均值，再与全行均值 4 比较。</figcaption>
  </figure>
</template>
