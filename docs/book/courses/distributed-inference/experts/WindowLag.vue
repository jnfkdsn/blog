<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["保持原表","立即启用","等 1 轮","等 2 轮"]
const kinds=[0,0,1,1,1,0,0,0]
const result=computed(()=>{
 let active=0,waiting=null,total=0
 const rows=kinds.map((x,i)=>{
   let fee=0
   if(waiting && waiting.at===i){active=waiting.to;waiting=null}
   if(pick.value&&!waiting&&i>=2&&kinds[i-1]===kinds[i-2]&&active===kinds[i-1]){
      fee=1
      if(pick.value===1)active=1-active
      else waiting={at:i+pick.value-1,to:1-active}
   }
   const t=x===active?5:3
   total+=fee+t
   return {i,x,active,fee,t}
 })
 return {rows,total,waiting}
})
</script>

<template>
  <figure class="di cp ep" data-demo="WindowLag">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">窗口 · 输入 · 使用的表 · 服务与切换</div>
    <div class="cells" style="--n:4">
      <div v-for="r in result.rows" :key="r.i" :class="{mark:r.t===5,on:r.t===3}">
        {{r.i}} · {{'甲乙'[r.x]}}<br>{{'旧新'[r.active]}}表<br><b>{{r.t}}{{r.fee?' + 1':''}}</b>
      </div>
    </div>
    <div class="readout" aria-live="polite">总计 {{result.total}} 拍。{{result.waiting?'最后一单要等到窗口 '+result.waiting.at+' 才生效。':'期末没有未完成的订单。'}}</div>
    <figcaption>每格的 5 或 3 是服务时间。加号后的 1 是本轮发起切换的代价，记在发起时。准备期可以同时处理其他批次。</figcaption>
  </figure>
</template>
