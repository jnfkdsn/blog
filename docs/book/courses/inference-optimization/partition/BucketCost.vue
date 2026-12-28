<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const big=ref(0),limit=ref(0)
const sets=[[5],[8],[2,5],[2,8],[5,8]]
const price={2:3,5:7,8:4}
const options=computed(()=>sets.filter(p=>(big.value||!p.includes(8))&&p.length<=limit.value+1).map(p=>{
  const serve=[2,5].map(r=>p.find(b=>b>=r))
  return {p,serve,sum:7*p.length+3*price[serve[0]]+price[serve[1]]}
}))
const best=computed(()=>Math.min(...options.value.map(x=>x.sum)))
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">三次 2 行，一次 5 行，始终选最小可用桶</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['只用 2、5','加入 8']" :key="label" :aria-pressed="big===j" @click="big=j">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,j) in ['最多一桶','最多两桶']" :key="label" :aria-pressed="limit===j" @click="limit=j">{{ label }}</button></div>
    <div class="canvas"><div class="readout" v-for="item in options" :key="item.p.join()" :class="{accent:item.sum===best}">
<span>常驻 {{item.p.join('、')}}</span><span>分别用 {{item.serve.join('、')}}</span><b>费用 {{item.sum}}</b></div></div>
<div class="result" aria-live="polite">最低费用 {{best}}。每个桶的建造费为 7，每次执行再按桶计费。</div>
  </div>
  <figcaption>仅列出覆盖全部输入的集合。八行单次费用小于五行，加入新桶不一定改善已有方案。</figcaption>
</figure>
</template>
