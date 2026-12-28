<script setup>
import {ref,computed} from 'vue'
const a=[[0,2],[2,3],[4,4]], b=[[1,5],[2,-3],[4,6],[5,7]]
const mul=ref(false), step=ref(2)
const trace=computed(()=>{
  let p=0, q=0
  const out=[], rows=[]
  while(p<a.length&&q<b.length||!mul.value&&(p<a.length||q<b.length)){
    const i=a[p]?.[0]??Infinity, j=b[q]?.[0]??Infinity
    const k=Math.min(i,j), both=i===j
    const v=both?(mul.value?a[p][1]*b[q][1]:a[p][1]+b[q][1]):i<j?a[p][1]:b[q][1]
    const emit=both||!mul.value
    if(emit)out.push([k,v])
    rows.push({p,q,k,emitted:[...out],tail:!a[p]||!b[q],emit,v,advance:both?'双方':i<j?'左边':'右边'})
    if(i===k)p++
    if(j===k)q++
  }
  return rows
})
const row=computed(()=>trace.value[step.value])
function mode(x){mul.value=x;step.value=Math.min(step.value,trace.value.length-1)}
</script>

<template>
  <section class="bench device-plot domain" aria-label="逐步对照整数加法与乘法的双路合并">
    <div class="cap"><strong>按最小坐标推进</strong><small>每格为 坐标 · 值</small></div>
    <div class="bar"><button :aria-pressed="!mul" @click="mode(false)">加法</button><button :aria-pressed="mul" @click="mode(true)">乘法</button></div>
    <div v-for="(list,l) in [a,b]" :key="l">
      <small>{{l===0?'左侧 A':'右侧 B'}} · {{list[l===0?row.p:row.q]?'本步开始时的游标':'已经耗尽'}}</small>
      <div class="cells" style="--n:4"><span v-for="([k,v],n) in list" :key="n" :class="{on:n===(l===0?row.p:row.q)}">{{k}} · {{v}}</span></div>
    </div>
    <div class="bar"><button v-for="(_,n) in trace" :key="n" :aria-pressed="n===step" @click="step=n">步 {{n+1}}</button></div>
    <div class="stack"><div class="band"><b>{{row.tail?'尾段 for':'共同 while'}}</b> 坐标 {{row.k}}，{{row.emit?'写入 '+row.v:'跳过'}}，推进{{row.advance}}</div></div>
    <small>本步结束后的输出记录</small>
    <div class="cells" style="--n:5"><span v-for="[k,v] in row.emitted" :key="k" :class="{on:k===row.k}">{{k}} · {{v}}</span></div>
    <div class="result" aria-live="polite">已存 {{row.emitted.length}} 项，非零 {{row.emitted.filter(t=>t[1]!==0).length}} 项。{{step===trace.length-1?(mul?'A 耗尽。B 的坐标 5 不再匹配，结束。':'尾段已经交出最后一项。'):'下一步从还没越过的坐标开始。'}}</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
