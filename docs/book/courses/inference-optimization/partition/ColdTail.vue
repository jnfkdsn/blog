<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const i=ref(0)
const at=computed(()=>[0,90,99][i.value])
const lat=computed(()=>{
  let end=0
  return Array.from({length:100},(_,j)=>{
    end=Math.max(2*j,end)+1+(at.value===j?20:0)
    return end-2*j
  })
})
const p99=computed(()=>[...lat.value].sort((a,b)=>a-b)[98])
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同样一次 20 ms 冷停顿，改变它到达的位置</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['第 1 项','第 91 项','第 100 项']" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div>
    <div class="note">响应时间，纵轴最高 21 ms</div><div class="queue"><i v-for="(t,j) in lat" :key="j" :style="{height:100*t/21+'%'}" :class="{first:j===at}"></i></div>
<div class="readout"><span>请求 1</span><span>请求 100</span></div>
<div class="result" aria-live="polite">超过 1 ms 的有 {{lat.filter(t=>t>1).length}} 个，平均 {{(lat.reduce((a,b)=>a+b,0)/100).toFixed(2)}} ms，P99 为 {{p99}} ms。</div>
  </div>
  <figcaption>合成到达序列。从左至右每列代表一次到达，最高一列对应发生冷停顿的请求。</figcaption>
</figure>
</template>

<style scoped>
.queue{display:flex;align-items:end;height:110px;gap:1px;background:var(--box)}.queue i{flex:1;background:var(--tone)}.queue .first{background:var(--alert)}
</style>
