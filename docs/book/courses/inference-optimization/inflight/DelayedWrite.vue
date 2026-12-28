<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import rows from '../../../../../examples/inference-optimization/results/inflight/rows.json'
const mode=ref(1),phase=ref(1)
const d=computed(()=>rows.data[mode.value?'bad':'padded'])
const view=computed(()=>d.value[phase.value?'next':'now'])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">向同一条历史继续追加，比较整份词表</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['保留隔离','重写 A 的位置 16']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,i) in ['本次输出','追加 882、11 后']" :key="label" :aria-pressed="phase===i" @click="phase=i">{{ label }}</button></div>
    <div class="canvas">A 的历史
    <div class="cells"><span v-for="n in 17" :key="n" :class="{warn:n===17&&mode}">{{n===17&&mode?'错':n-1}}</span></div></div>
    <div v-for="(r,i) in view" :key="i" class="meter"><div class="readout"><b>{{'CA'[i]}} · TV {{r.tv.toFixed(6)}}</b><span>参照 {{r.top[1]}} · 实际 {{r.top[0]}}</span></div><div class="lane"><i :style="{width:100*r.tv+'%'}"></i></div></div>
    <div class="result" aria-live="polite">A 有 {{view[1].changed}} 个词元的分数发生变化。</div>
  </div>
  <figcaption>格子显示本次追加后的 A，长条表示概率距离，满长为 1。正常填充以四行为参照，故障以六行正常填充为参照。</figcaption>
</figure>
</template>

<style scoped>
.cells{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:3px}.cells span{background:var(--vp-c-bg);padding:4px 0;text-align:center}.cells .warn{outline:1px dashed currentColor}
</style>
