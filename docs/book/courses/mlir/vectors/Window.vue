<script setup>
import { ref, computed } from 'vue'
const r=ref(2), c=ref(3), mode=ref(0)
const modes=['原方向','交换行列','只读一行','广播一行']
const input=Array.from({length:15},(_,p)=>10*Math.floor(p/5)+p%5)
const result=computed(()=>Array.from({length:mode.value===2?3:6},(_,i)=>{
  const u=mode.value===0?Math.floor(i/3):mode.value===1?i%2:0
  const v=mode.value===1?Math.floor(i/2):i%3
  return r.value+u<3&&c.value+v<5?10*(r.value+u)+c.value+v:-1
}))

</script>

<template>
  <section class="bench" aria-label="向量传送映射">
    <div class="bar"><button v-for="(label,i) in modes" :key="i" :aria-pressed="mode===i" @click="mode=i">{{label}}</button></div>
    <div class="bar">
      <label>行 {{r}}<input type="range" min="0" max="2" v-model.number="r"></label>
      <label>列 {{c}}<input type="range" min="0" max="4" v-model.number="c"></label>
    </div>
    <div>来源矩阵 · 框内为起点</div>
    <div class="matrix" style="--n:5">
      <span v-for="cell in input" :key="cell" :class="{hit:result.includes(cell),selected:cell===r*10+c}">{{cell}}</span>
    </div>
    <div>结果 · {{['(i,j)','(j,i)','(j)','(0,j)'][mode]}}</div>
    <div class="matrix" :style="{'--n':mode===1?2:3}">
      <span v-for="(cell,i) in result" :key="i" :class="cell<0?'off':'hit'">{{cell}}</span>
    </div>
    <div class="result" aria-live="polite">用到 {{input.filter(v=>result.includes(v)).length}} 个不同的来源位置，填充 {{result.filter(v=>v<0).length}} 项。{{mode===3?'向量第二行重复第一行。':''}}</div>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
