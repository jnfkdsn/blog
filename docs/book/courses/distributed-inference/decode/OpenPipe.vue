<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const slow=ref(false)
const n=ref(6)
const lines=computed(()=>{
 const free=[0,0,0], a=[[],[],[]]
 for(let i=0;i<n.value;i++){
  let t=0
  for(const [s,d] of [slow.value&&i===2?7:2,1,3].entries()){
   const start=Math.max(t,free[s])
   if(start>free[s])a[s].push({d:start-free[s],i:-1})
   a[s].push({d,i})
   t=free[s]=start+d
  }
 }
 return {rows:a,end:free[2]}
})
</script>
<template>
  <figure class="di" data-demo="OpenPipe">
<div class="choose"><button v-for="j in [2,6]" :key="j" :aria-pressed="n===j" @click="n=j;slow=false">{{j}} 批</button><button :aria-pressed="slow" @click="n=6;slow=!slow">第三批首级变慢</button></div>
<div v-for="(l,s) in lines.rows" :key="s"><div class="tally">{{['首级','传输','末级'][s]}}<span>{{l.reduce((a,r)=>a+r.d,0)}} ms 完成</span></div>
<div class="track"><span v-for="(r,i) in l" :key="i" :class="{other:r.i%2===1,idle:r.i<0}" :style="{width:100*r.d/lines.end+'%'}">{{r.i>=0&&s!==1?r.i+1:''}}</span></div></div>
<div class="readout" aria-live="polite">共 {{lines.end}} ms。{{slow?'第三批到达前，末级在 9 到 12 ms 之间空闲。':'末级从 3 ms 开始连续处理各批。'}}</div>
<figcaption>从同一时刻起算，条内数字是微批号，灰色为空闲。第三批首级可从 2 ms 增至 7 ms。时间是假设值。</figcaption>
  </figure>
</template>
