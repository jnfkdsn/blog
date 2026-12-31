<script setup>
import "./context.css"
import { ref, computed } from "vue"
const i=ref(1)
const fraction=computed(()=>[.1,.2,.5][i.value])
const avg=computed(()=>95*fraction.value-15)
</script>

<template>
  <figure class="di cp" data-demo="Payback">
    <div class="choose"><button v-for="(s,j) in ['长请求占 10%','长请求占 20%','长请求占 50%']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="pair"><div>还剩 10 步<br><b class="hot">多等 15 ms</b></div><div>还剩 200 步<br><b class="value">节约 80 ms</b></div></div>
    <div class="bar"><i class="extra" :style="{width:(100-100*fraction)+'%'}"></i><i :style="{width:100*fraction+'%'}"></i></div>
    <div class="readout" aria-live="polite">变慢的占 {{100-100*fraction}}%。平均净收益 {{avg>0?'+':'−'}}{{Math.abs(avg).toFixed(1)}} ms。</div>
    <figcaption>切换额外等待 20 ms，随后每步节约 0.5 ms。这里只变化两类请求的构成。</figcaption>
  </figure>
</template>
