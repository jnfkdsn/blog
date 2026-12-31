<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
const d=ref(2)
const orders=[['读 x','翻倍','读 y','相加','存和'],['读 x','读 y','翻倍','相加','存和']]
const deps={'读 x':[],'读 y':[],'翻倍':['读 x'],'相加':['翻倍','读 y'],'存和':['相加']}
function issue(order){
  const ready={},slots=[]
  for(const op of order){
    const t=Math.max(slots.length+1,...deps[op].map(s=>ready[s]))
    while(slots.length<t-1)slots.push('·')
    slots.push(op)
    ready[op]=t+(op.startsWith('读')?d.value:1)
  }
  return slots
}
const runs=computed(()=>orders.map(issue))
</script>
<template>
<figure class="ckt schedule">
 <div class="bar"><label>加载距离 d = {{d}} 拍<input type="range" min="1" max="5" v-model.number="d"></label></div>
 <div class="grid">
   <b>发射拍</b><b>原顺序</b><b>加载提前</b>
   <template v-for="(op,i) in runs[0]" :key="i">
     <div>{{i+1}}</div>
     <div v-for="(r,k) in runs" :key="k" :class="{hot:r[i]?.startsWith('读'),idle:r[i]==='·'}">{{r[i]}}</div>
   </template>
 </div>
 <div class="answer" aria-live="polite">末条发射在第 {{runs[0].length}} 拍和第 {{runs[1].length}} 拍。点号表示仍在等源，空白表示已经发完。</div>
</figure>
</template>
<style scoped>
.schedule .grid{grid-template-columns:1fr 1.6fr 1.6fr}
.schedule .grid div{border-radius:4px;background:var(--vp-c-bg)}
.schedule .grid .hot{background:var(--tint);font-weight:650}
.schedule .grid .idle{background:var(--vp-c-warning-soft)}
</style>
