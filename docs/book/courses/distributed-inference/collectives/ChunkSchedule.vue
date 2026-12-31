<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const k=ref(2), count=ref(2)
const horizon=computed(()=>k.value<=4?22:32)
const duration=computed(()=>[6/k.value,8/k.value+1,4/k.value])
const slots=computed(()=>{
 const free=[0,0,0]
 const reusable=Array(count.value).fill(0)
 return Array.from({length:k.value},(_,j)=>{
   const slot=j%count.value
   let ready=reusable[slot]
   return duration.value.map((d,i)=>{
    const t=Math.max(ready,free[i])
    ready=free[i]=t+d
    if(i===1) reusable[slot]=ready
    return {t,d,end:ready}
   })
 })
})
const end=computed(()=>slots.value.at(-1)[2].end)
</script>
<template>
  <figure class="di" data-demo="ChunkSchedule">
<div class="choose"><button v-for="n in [2,1]" :key="n" :aria-pressed="count===n" @click="count=n">{{n===2?'双槽':'单槽'}}</button></div>

<div class="choose blocks"><button v-for="v in [1,2,3,4,8,16]" :key="v" :aria-pressed="k===v" @click="k=v">{{v}} 块</button></div>
<div class="state">
<div v-for="(label,i) in ['源端计算','传输','目的端计算']" :key="label">{{label}} · 每块 {{Number(duration[i].toFixed(2))}} μs
<div class="rail"><i v-for="(row,j) in slots" :key="j" :class="{alt:i===1}" :style="{left:row[i].t/horizon*100+'%',width:row[i].d/horizon*100+'%'}"></i></div></div>
<div class="axis"><span>0</span><span>{{horizon/2}}</span><span>{{horizon}} μs</span></div>
</div>
<div class="readout" aria-live="polite">最早完成 {{Number(end.toFixed(2))}} μs，其中传输通道忙 {{8+k}} μs。<span v-if="k>1">第二块在 {{Number(slots[1][0].t.toFixed(2))}} μs 开始计算。</span></div>
<figcaption>每条轨道从左往右依次处理各块。源端从计算开始到传输结束占用一个槽。相同块数下两种排法共用时间轴，没有使用设备计时。</figcaption>
  </figure>
</template>
<style scoped>
.di .blocks {display:grid;grid-template-columns:repeat(6,1fr)}
.di .blocks button {padding:6px 1px}
@container (max-width:390px){.di .blocks {grid-template-columns:repeat(3,1fr)}}
.di .axis{display:flex;justify-content:space-between;font-size:13px}.di .rail i{box-shadow:inset -1px 0 var(--vp-c-bg)}
</style>
