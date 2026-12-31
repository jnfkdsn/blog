<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
import data from './samples.js'
const pitch=ref(64),step=ref(5),ways=ref(1)
const block=(i,j)=>Math.floor((pitch.value*i+4*j)/16)
const lookup=computed(()=>{
  const sets=Array.from({length:4/ways.value},()=>[])
  let misses=0, rows=[]
  for(let j=0;j<4;j++)for(let i=0;i<4;i++){
    const q=block(i,j),idx=q%sets.length,group=sets[idx],hit=group.includes(q)
    if(hit)group.splice(group.indexOf(q),1)
    else misses++
    const old=group.length===ways.value?group.pop():null
    group.unshift(q)
    rows.push({i,j,q,idx,hit,old,layout:sets.map(g=>[...g]),misses})
  }
  return rows
})
const item=computed(()=>lookup.value[step.value-1])
const record=computed(()=>data.tiles.find(x=>x.height===4&&x.pitch===pitch.value))
</script>
<template>
<figure class="ckt matrix">
  <div class="top"><span>4 行 × 4 列 · 格内为相对块号</span><small>按列向下读取</small></div>
  <div class="bar"><button v-for="p in [16,64,68,80]" :key="p" @click="pitch=p" :aria-pressed="pitch===p">{{p}} B</button></div>
  <div class="bar"><button v-for="e in [1,2,4]" :key="e" @click="ways=e" :aria-pressed="ways===e">{{4/e}} 组 {{e}} 路</button></div>
  <div class="grid">
    <template v-for="i in 4" :key="i"><button v-for="j in 4" :key="j" @click="step=i+4*(j-1)"
      :aria-pressed="step===i+4*(j-1)" :class="{past:i+4*(j-1)<step}" :aria-label="'第 '+(i+4*(j-1))+' 次读取，块 '+block(i-1,j-1)">{{block(i-1,j-1)}}</button></template>
  </div>
  <div class="bar"><label>第 {{step}} 次<input type="range" min="1" max="16" v-model.number="step"></label></div>
  <div class="grid">
    <span class="tile" v-for="(g,i) in item.layout" :key="i" :style="{gridColumn:'span '+ways}" :class="{hot:item.idx===i}">组 {{i}}<br>{{g.join(' · ')||'–'}}</span>
  </div>
  <div class="answer" aria-live="polite">块 {{item.q}} 到组 {{item.idx}}，{{item.hit?'命中':item.old===null?'占空位':'逐出块 '+item.old}}。到这里未命中 {{item.misses}} 次，读完整个矩阵共未命中 {{lookup[15].misses}} 次。<span v-if="ways===1">实跑记录为 {{record.misses}} 次。</span></div>
</figure>
</template>
<style scoped>
.matrix .grid{grid-template-columns:repeat(4,1fr);margin-bottom:12px}
.matrix .past{border-color:var(--mute);border-style:dashed}.matrix .grid .tile{font-size:13px}
</style>
