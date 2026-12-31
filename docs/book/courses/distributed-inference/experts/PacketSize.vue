<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["变长 · 8 维","等长 · 8 维","变长 · 2048 维","等长 · 2048 维"]
const p=computed(()=>{
 const big=pick.value>1, n=pick.value%2?12:(big?4:5), k=big?8:2, h=big?2048:8
 const fields=[['激活与结果',8*h*n],['去回程整数',8*(12+2*k)*n],['系数',4*k*n],['计数',pick.value%2?0:48]]
 return {n,k,h,fields,total:fields.reduce((a,x)=>a+x[1],0)}
})
</script>

<template>
  <figure class="di cp ep" data-demo="PacketSize">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="legend">每行选 {{p.k}} 位专家 · {{p.n}} 个远端传输槽</div>
    <div v-for="[label,n] of p.fields" :key="label">
      <div class="tally"><span>{{label}}</span><b>{{n}} B</b></div>
      <div class="bar"><i :class="{extra:label!=='激活与结果'}" :style="{width:n/p.total*100+'%'}"></i></div>
    </div>
    <div class="readout" aria-live="polite">全组发送 <strong>{{p.total}} B</strong>，向量占 {{(p.fields[0][1]/p.total*100).toFixed(1)}}%。</div>
    <figcaption>小模型与 Qwen 两行各有一对可比较的运行。不同宽度之间，选择数和有效行数也在变化。长度按同一方案的总字节归一化。</figcaption>
  </figure>
</template>
