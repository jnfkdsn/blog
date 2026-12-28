<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const i=ref(1),h=ref(1)
const batch=computed(()=>[4,7,8][i.value])
const length=computed(()=>[513,2177,3073][h.value])
const p=computed(()=>{
  const u=5*batch.value,n=Math.ceil(length.value/256),items=[]
  if(u>=.8*48)return {u,n,items,s:1}
  for(let s=1;s<=n;s++){
    if(s>1 && Math.ceil(n/s)===Math.ceil(n/(s-1)))continue
    const w=Math.ceil(u*s/48)
    items.push({s,w,value:u*s/(48*w)})
  }
  const gate=.85*Math.max(...items.map(a=>a.value))
  return {u,n,items,gate,s:items.find(a=>a.value>=gate).s}
})
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">复算 Flash 分派中的候选段数</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['4 条','7 条','8 条']" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,j) in ['513 个键','2177 个键','3073 个键']" :key="label" :aria-pressed="h===j" @click="h=j">{{ label }}</button></div>
    <div class="canvas">初始任务 {{p.u}}　键块 {{p.n}}
  <div v-for="a in p.items" :key="a.s" class="meter">
    <div class="readout"><span>{{a.s}} 段 · {{a.w}} 波</span><b>{{(a.value*100).toFixed(2)}}%</b></div>
    <div class="lane"><i :style="{width:a.value*100+'%',opacity:a.s===p.s?1:.42}"></i><em :style="{left:p.gate*100+'%'}"></em></div>
  </div></div>
  <div class="result" aria-live="polite">{{p.items.length?'竖线标出门槛 '+(p.gate*100).toFixed(2)+'%。':'初始任务已达 38.4，直接返回。'}} 选择 {{p.s}} 段。额外分段暂存 {{p.s===1?0:4*p.s*batch*5*3*65}} 字节。</div>
  </div>
  <figcaption>仅适用于文中固定的 24 个 SM、头分组、头宽与单查询路径。条形表示启发式评分，未测量执行时间。</figcaption>
</figure>
</template>

<style scoped>
.lane em{border-left:2px solid var(--vp-c-text-1);position:absolute;height:100%}
</style>
