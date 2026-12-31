<script setup>
import "./context.css"
import { ref, computed } from "vue"
const i=ref(0)
const w=computed(()=>i.value===2?1/(1+Math.exp(-2)):0.8)
</script>

<template>
  <figure class="di cp" data-demo="LogUnits">
    <div class="choose"><button v-for="(s,j) in ['自然底','底 2','底 2 误作 e']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="path"><span>传 0 和 {{i===0?'ln 4':'2'}}</span>→<span>{{i===1?'2 的幂':'自然指数'}}</span>→<span>1 和 {{i===2?'7.389':'4'}}</span></div>
    <div class="bar"><i :style="{width:(100-100*w)+'%'}"></i><i class="extra" :style="{width:(100*w)+'%'}"></i></div>
    <div class="readout" aria-live="polite">第二片占 {{(w*100).toFixed(2)}}%　输出 <b :class="{hot:i===2}">{{(10*w).toFixed(3)}}</b></div>
    <figcaption>第一片值为 0，第二片值为 10。图中先恢复分母便于手算，实际归并先减去公共尺度。</figcaption>
  </figure>
</template>
