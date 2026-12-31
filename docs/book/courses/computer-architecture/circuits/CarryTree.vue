<script setup>
import {computed,ref} from 'vue'
import './circuit.css'
// K, P, G are functions given by their values on input 0 and 1.
const ports = [[0,0],[0,1],[1,1]], names=['截断','传递','生成']
const bits=ref([2,1,1,1]), cin=ref(0)
const layers=computed(()=>{
 const rows=[bits.value.slice()]
 for(let k=1;k<4;k*=2) {
   const prev=rows.at(-1)
   rows.push(prev.map((high,i)=>i<k?high:ports[prev[i-k]].reduce((a,x)=>a+ports[high][x],0)))
 }
 return rows
})
const columns=[3,2,1,0]
</script>
<template>
<div class="ckt">
 <div class="top">四位前缀 <button @click="bits=[1,1,1,1]">全部传递</button></div>
 <div class="small">点选各位，依次切换截断、传递和生成。最低位在右。</div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <span v-for="i in columns" :key="i">位 {{i}}</span>
  <button v-for="i in columns" :key="i" :aria-label="'第 '+i+' 位 '+ names[bits[i]]" @click="bits[i]=(bits[i]+1)%3">{{names[bits[i]]}}</button>
 </div>
 <template v-for="r in [1,2]" :key="r">
   <div class="small" style="margin:9px 0 4px">第 {{r}} 轮 · 右邻段距离 {{1<<(r-1)}} 位</div>
   <div class="grid" style="grid-template-columns:repeat(4,1fr)">
    <div class="tile" v-for="i in columns" :key="i" :class="{hot:layers[r][i]===2}">
      <span class="small">[{{i}}:{{Math.max(0,i+1-(1<<r))}}]</span>
      <b>{{names[layers[r][i]]}}</b>
    </div>
   </div>
 </template>
 <div class="bar" style="margin-top:12px"><button @click="cin=1-cin">输入进位 c₀ = {{cin}}</button><span class="small">[高位:低位] 表示覆盖区间</span></div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)" aria-live="polite">
   <div class="tile" v-for="i in columns" :key="i" :class="{hot:ports[layers[2][i]][cin]}">c{{i+1}} = {{ports[layers[2][i]][cin]}}</div>
 </div>
</div>
</template>
