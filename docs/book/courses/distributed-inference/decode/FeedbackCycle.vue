<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const count=ref(1)
const sim=computed(()=>{
 const free=[0,0,0], ready=Array(count.value).fill(0), a=[]
 for(let i=0;i<6;i++){
   const k=i%count.value
   const start=Math.max(free[0],ready[k])
   free[0]=start+2
   free[1]=Math.max(free[0],free[1])+1
   free[2]=Math.max(free[1],free[2])+3
   ready[k]=free[2]+2
   a.push({k,start,end:ready[k]})
 }
 return a
})
</script>
<template>
  <figure class="di" data-demo="FeedbackCycle">
<div class="choose"><button v-for="n in [1,2,3]" :key="n" :aria-pressed="count===n" @click="count=n">{{n}} 条链</button></div>
<div class="legend">前六次启动及反馈到达时间，单位 ms</div>
<div v-for="(r,i) in sim" :key="i" class="tally" style="flex-wrap:nowrap">
<strong>{{'甲乙丙'[r.k]}}</strong>
<div class="rail" style="flex:1"><i :class="{alt:r.k!==0}" :style="{left:r.start*100/48+'%',width:(r.end-r.start)*100/48+'%'}"/></div>
<span style="min-width:5em;text-align:right">{{r.start}} → {{r.end}}</span></div>
<div class="readout" aria-live="polite">第六批在 {{sim[5].end}} ms 收到反馈。稳定速率上限约 {{Math.min(1000/3,count*125).toFixed(0)}} 批/秒。</div>
<figcaption>固定次序，允许每条链一就绪就再发。每个条带包含计算、传输、排队和返回。读者程序另有按轮收齐反馈的限制。</figcaption>
  </figure>
</template>
