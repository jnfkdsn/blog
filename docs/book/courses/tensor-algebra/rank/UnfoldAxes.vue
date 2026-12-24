<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const diagonal=ref(false), row=ref(0), picked=ref(7)
const axes='ijk'
const rest=computed(()=>[0,1,2].filter(a=>a!==row.value))
const coordinates=Array.from({length:8},(_,n)=>[n>>2,(n>>1)&1,n&1])
const values=computed(()=>coordinates.map(([i,j,k])=>diagonal.value?Number(i===j && j===k):j===k?1+i:0))
function key(n){ return [row.value,...rest.value].map(a=>coordinates[n][a]).join('') }
const order=computed(()=>coordinates.map((_,n)=>n).sort((m,n)=>Number(key(m))-Number(key(n))))
</script>
<template>
<figure class="ta-figure">
 <figcaption>在原切片中选一格，改变展开方式</figcaption>
 <div class="ta-bar"><button v-for="(label,n) in ['I 与 2I','两个单点']" :key="n" :aria-pressed="diagonal===!!n" @click="diagonal=!!n">{{ label }}</button></div>
 <div class="slices">
  <div v-for="i in [0,1]" :key="i">
   <small>i = {{ i }}，行 j 列 k</small>
   <div class="ta-grid" style="--n:2">
    <button v-for="n in [0,1,2,3].map(v=>4*i+v)" :key="n" :aria-label="'选取 '+coordinates[n].join(',')+' 的 '+values[n]" :aria-pressed="n===picked" @click="picked=n">{{ values[n] }}</button>
   </div>
  </div>
 </div>
 <div class="ta-bar">行轴
  <button v-for="(axis,n) in axes" :key="n" :aria-pressed="row===n" @click="row=n">{{ axis }}</button>
 </div>
 <div class="ta-grid" style="--n:4">
  <small v-for="n in order.slice(0,4)" :key="n">{{ rest.map(a=>axes[a]).join('') }} = {{ key(n).slice(1) }}</small>
  <span class="ta-cell" v-for="n in order" :key="n" :class="{'ta-hit':picked===n}">{{ values[n] }}</span>
 </div>
 <div class="ta-note">({{ coordinates[picked].join(', ') }}) 对应第 {{ key(picked)[0] }} 行，列坐标 {{ key(picked).slice(1) }}。{{ !diagonal && row===0?'第二行是第一行的两倍，秩为 1。':'两行的非零位置互不相交，秩为 2。' }}</div>
</figure>
</template>
<style scoped>
.slices{display:grid; grid-template-columns:1fr 1fr;gap:16px;text-align:center;margin-bottom:16px}
</style>
