<script setup>
import {computed,ref} from 'vue'
import '../unit.css'
const a=ref([[0,2],[1,1]])
function transpose(){
 const [r,s]=a.value
 a.value=[[r[0],s[0]],[r[1],s[1]]]
}
const best=computed(()=>a.value.map(r=>Math.max(...r)))
const sums=computed(()=>[0,1].map(j=>a.value[0][j]+a.value[1][j]))
const common=computed(()=>[0,1].filter(j=>a.value.every((r,i)=>r[j]===best.value[i])))
</script>
<template>
 <figure class="ta-figure">
  <figcaption>点击格子，在 0、1、2 之间切换</figcaption>
  <div class="ta-bar">
   <button @click="a=[[0,2],[1,1]]">初始分数</button>
   <button @click="transpose">转置分数表</button>
   <button @click="a=[[1,0],[0,1]]">分列最优</button>
   <button @click="a=[[1,1],[0,1]]">第一行并列</button>
   <button @click="a=[[2,1],[1,0]]">同列最优</button>
  </div>
  <div class="ta-grid" style="--n:4">
    <small>设备 ↓</small><small>配置 0</small><small>配置 1</small><small>行最大值</small>
    <template v-for="(r,i) in a" :key="i">
     <span class="ta-cell">设备 {{i}}</span>
     <button v-for="(v,j) in r" :key="j" :aria-label="'第 '+i+' 行第 '+j+' 列，当前值 '+v" :class="{'ta-hit':v===best[i]}" @click="a[i][j]=(v+1)%3">{{v}}</button>
     <span class="ta-cell">{{best[i]}}</span>
    </template>
    <span class="ta-cell">列和</span>
    <span class="ta-cell" :class="{'ta-alt':common.includes(j)}" v-for="(s,j) in sums" :key="j">{{s}}</span>
    <span aria-hidden="true"></span>
  </div>
  <div class="ta-note" aria-live="polite">共用一列 {{Math.max(...sums)}} = max({{sums.join(', ')}})<br/>
   逐行选择 {{best[0]+best[1]}} = {{best.join(' + ')}}<br/>
   {{common.length?'公共最大列为 '+common.join('、')+'。':'两行没有共同的最大列。'}}</div>
 </figure>
</template>
