<script setup>
import {ref,computed} from 'vue'
const n=ref(-1)
const biased=computed(()=>24576*n.value+8192)
const scaled=computed(()=>Math.floor(biased.value/16384))
const raw=computed(()=>128+scaled.value)
const clamped=computed(()=>Math.min(255,Math.max(0,raw.value)))
</script>

<template>
  <section class="bench device-plot domain" aria-label="定点乘数、舍入与限幅分步演算">
    <strong>从中心化的和到输出码</strong>
    <div class="line"><label>n = {{n}}<input v-model.number="n" type="range" aria-label="中心化的和" min="-256" max="254"></label></div>
    <div class="bar"><button v-for="x in [-86,-85,-2,-1,1,84,85]" :key="x" :aria-pressed="n===x" @click="n=x">{{x}}</button></div>
    <div class="stack">
      <div class="band"><small>换成输出单位，尚未舍入</small><b>{{1.5*n}} 格</b></div>
      <div class="band"><small>n × 24576 + 8192</small><b>{{biased}}</b></div>
      <div class="band"><small>算术右移 14 位</small><b>{{scaled}}</b></div>
      <div class="band" :class="{edge:clamped!==raw}"><small>加零点 128</small><b>{{raw}}</b></div>
    </div>
    <div class="result" aria-live="polite">输出码 <b>{{clamped}}</b>。{{clamped!==raw?'限幅前直接截成八位会得到 '+(raw&255)+'。':n%2?'恰好半格，选数值较大的格点。':'这次正好落在整数格点。'}}</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
