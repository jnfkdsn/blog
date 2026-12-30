<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const layout=ref(0),extra=ref(true)
const n=computed(()=>2+Number(extra.value))
const v=computed(()=>layout.value?[466968,466968]:[8320,160])
</script>
<template>
  <figure class="di" data-demo="GridCut">
<div class="choose"><button v-for="(s,i) in ['按流水级','按张量分片']" :key="s" :aria-pressed="layout===i" @click="layout=i">{{s}}</button></div>
<div class="choose"><button :aria-pressed="extra" @click="extra=!extra">副本 1 也有一批</button></div>
<div class="pair"><div v-for="(t,j) in ['左 → 右','右 → 左']" :key="j">
<strong>{{t}}</strong><div class="bar"><i :class="{extra:j===1}" :style="{width:v[j]*100/Math.max(...v)+'%'}"/></div>
{{v[j]}} × {{n}}<br><b>{{v[j]*n}} B</b></div></div>
<div class="readout" aria-live="polite">{{layout?'每批两组 TP 跨机，反馈留在本机。':'每批两条 PP 路径跨机，含两份反馈。'}}最忙方向共 {{Math.max(...v)*n}} B。</div>
<figcaption>只统计当前放置下的跨机有效载荷。条长以当前较忙的方向为满格。两个副本可以独立运行。</figcaption>
  </figure>
</template>
