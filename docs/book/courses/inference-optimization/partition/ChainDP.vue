<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const j0=ref(3)
const w=[[0,3,5,Infinity,Infinity],[0,0,4,5,8],[0,0,0,4,5],[0,0,0,0,3]]
const dp=[{value:0,path:[0]}],steps=[]
for(let j=1;j<=4;j++){
  const options=dp.map(({value,path},i)=>({prefix:value,segment:w[i][j],value:value+w[i][j],path:[...path,j]}))
  steps.push(options)
  dp.push(options.reduce((a,b)=>a.value<=b.value?a:b))
}
const win=computed(()=>dp[j0.value+1])
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">最后一段从哪里开始，完整费用才最低</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['到 A','到 B','到 C','到 D']" :key="label" :aria-pressed="j0===j" @click="j0=j">{{ label }}</button></div>
    <div class="canvas">
  <div v-for="(o,i) in steps[j0]" :key="i" class="readout" :class="{accent:o===win}">
    <span>{{i}} → {{j0+1}}</span><span v-if="Number.isFinite(o.value)">前缀 {{o.prefix}} ＋ 本段 {{o.segment}} ＝ {{o.value}}</span><span v-else>不可编译</span>
  </div></div><div class="result" aria-live="polite">最优路径 {{win.path.join(' → ')}}　费用 {{win.value}}</div>
  </div>
  <figcaption>选择终点查看所有最后一段。每个前缀的值来自较早终点的最优路径，费用使用上表的合成单位。</figcaption>
</figure>
</template>
