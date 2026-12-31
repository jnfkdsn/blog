<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["快链路","慢链路","先等 10 ms","每块 5.5 ms"]
const times=computed(()=>{
 let t=0
 return [14,...[1,2,3,4].map(i=>{
   const ready=i<=2?i:(pick.value===2?10:0)+(i-2)*[1,8,1,5.5][pick.value]
   t=Math.max(t,ready)+.5
   return .5+t+[12,9,5,0][i-1]
 })]
})
const best=computed(()=>Math.min(...times.value))
</script>

<template>
  <figure class="di cp ep" data-demo="TierCost">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">远端 {{['2','0.25','2','4/11'][pick]}} MiB/ms · 排队 {{pick===2?10:0}} ms</div>
    <div class="bars">
      <template v-for="(t,i) in times" :key="i">
        <span>{{i?'取 '+i+' 块':'重算'}}</span>
        <div class="bar"><i :style="{width:100*t/17+'%'}"></i></div>
        <b :class="{hot:t===best}">{{t}}</b>
      </template>
    </div>
    <div class="readout" aria-live="polite">取 {{times.indexOf(best)}} 块最快，共 {{best}} ms。全部取回需 {{times[4]}} ms。</div>
    <figcaption>每行从前缀起点取回指定块数，随后补算其余各块。横轴最大 17 ms，命中路径已计查询和安装。</figcaption>
  </figure>
</template>
