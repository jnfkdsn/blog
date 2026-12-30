<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const k=ref(0), t=ref(2)
const edge=computed(()=>Array.from({length:4},(_,r)=>{
 const s=(t.value-1)%3
 const b=(r+(t.value>3?0:-1)-s+4)%4
 const owners=Array.from({length:t.value>3?4:t.value},(_,j)=>(b+j+1)%4)
 const v=owners.reduce((sum,i)=>sum+5**i,0)
 const sum=v+(t.value<=3?5**((r+1)%4):0)
 return {r,b,pick:k.value===b,owners,v,sum}
}))
const focus=computed(()=>edge.value.find(e=>e.pick))
const pair=v=>'('+(v*(2*k.value+1))+', '+(v*(2*k.value+2))+')'
</script>
<template>
  <figure class="di" data-demo="RingWalk">
<div class="choose"><button v-for="i in 4" :key="i" :aria-pressed="k===i-1" @click="k=i-1">块 {{i-1}}</button></div>
<div class="choose"><button v-for="i in 6" :key="i" :aria-pressed="t===i" @click="t=i">第 {{i}} 轮</button></div>
<div class="lanes"><div v-for="e in edge" :key="e.r" class="state" :class="{active:e.pick}">
<b>秩 {{e.r}} → {{(e.r+1)%4}}</b><br>块 {{e.b}} · {{t<=3?'加':'复制'}}
</div></div>
<div class="readout" aria-live="polite">块 {{k}} 的消息 {{pair(focus.v)}} 来自秩 {{focus.owners.join('、')}} 的贡献。秩 {{(focus.r+1)%4}} {{t<=3?'加入自己的一份':'直接保存'}}，得到 {{pair(focus.sum)}}。</div>
<figcaption>每轮同时有四条消息。从第 3 轮切到第 4 轮，跟踪最后完成求和的秩发出什么。</figcaption>
  </figure>
</template>
<style scoped>
.lanes{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px;text-align:center}.lanes .state{padding:9px 3px;font-size:14px}@container (max-width:490px){.lanes{grid-template-columns:1fr 1fr}}
</style>
