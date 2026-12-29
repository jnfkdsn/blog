<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const temp=ref(0.8),p=ref(0.9)
const scores=[29,29,27,26.625,24.625]
const ids=[26081,12095,40858,1346,16567]
const rows=computed(()=>{
  const weights=scores.map(z=>Math.exp((z-29)/temp.value))
  const total=weights.reduce((s,x)=>s+x,0)
  let sum=0
  const output=weights.map((w,i)=>{const keep=sum/total<p.value;sum+=w;return {w,i,keep,portion:w/total,cum:sum/total}})
  const z=output.reduce((s,x)=>s+(x.keep?x.w:0),0)
  return output.map(x=>({...x,prob:x.keep?x.w/z:0}))
})
</script>

<template>
<figure class="ve" data-demo="Distribution">
<div class="controls"><button @click="temp=0.8;p=0.9">还原实测</button><button @click="p=0.97">Top-p 0.97</button></div>
<label>温度 {{temp.toFixed(2)}}<input type="range" v-model.number="temp" aria-label="温度" min="0.5" max="2" step="0.05"/></label>
<label>Top-p {{p.toFixed(2)}}<input type="range" v-model.number="p" aria-label="累计阈值" min="0.8" max="1" step="0.01"/></label>
<div aria-live="polite">
<div v-for="r in rows" :key="r.i" class="line">
<div class="subtitle"><b :class="r.keep?'label':'dim'">{{ids[r.i]}} · {{scores[r.i]}}</b><span>累计 {{(r.cum*100).toFixed(2)}}%</span><span>{{r.keep?'保留 '+(r.prob*100).toFixed(2)+'%':'排除'}}</span></div>
<div class="strip" style="min-height:7px"><span :class="r.keep?'history':'dash'" :style="{width:r.portion*100+'%'}"></span></div></div>
</div>
<figcaption>按首行前五项计算，条带是五项内的概率，右侧为截断并重新归一化的结果。改动参数后为数学推演。两项并列始终一起保留。</figcaption>
</figure>
</template>
