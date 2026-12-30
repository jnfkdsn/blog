<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const k=ref(2)
const duration=computed(()=>[6/k.value,8/k.value+1,4/k.value])
const slots=computed(()=>{
 const free=[0,0,0]
 return Array.from({length:k.value},()=>{
   let ready=0
   return duration.value.map((d,i)=>{
    const t=Math.max(ready,free[i])
    ready=free[i]=t+d
    return {t,d,end:ready}
   })
 })
})
const end=computed(()=>slots.value.at(-1)[2].end)
</script>
<template>
  <figure class="di" data-demo="ChunkSchedule">
<div class="choose"><button v-for="v in [1,2,3,4,8,16]" :key="v" :aria-pressed="k===v" @click="k=v">{{v}} 块</button></div>
<div class="state">
<div v-for="(label,i) in ['源端计算','传输','目的端计算']" :key="label">{{label}} · 每块 {{Number(duration[i].toFixed(2))}} μs
<div class="rail"><i v-for="(row,j) in slots" :key="j" :class="{alt:i===1}" :style="{left:row[i].t/25*100+'%',width:row[i].d/25*100+'%'}"></i></div></div>
<div class="axis"><span>0</span><span>12.5</span><span>25 μs</span></div>
</div>
<div class="readout" aria-live="polite">最早完成 {{Number(end.toFixed(2))}} μs，其中传输通道忙 {{8+k}} μs。</div>
<figcaption>每条轨道从左往右依次处理各块。固定总工作量和 25 μs 观察范围，没有使用设备计时。</figcaption>
  </figure>
</template>
<style scoped>
.di .axis{display:flex;justify-content:space-between;font-size:13px}.di .rail i{box-shadow:inset -1px 0 var(--vp-c-bg)}
</style>
