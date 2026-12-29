<script setup>
import {computed,ref} from 'vue'
const n=ref(1000)
const result=computed(()=>{
 const w=Math.fround(1/n.value)
 let y=0
 for(let i=0;i<n.value;i++)y=Math.fround(y+w)
 return {w,y}
})
const fmt=x=>Number(x.toPrecision(10))
</script>

<template>
  <section class="bench device-plot domain study" aria-label="全相同的值向量在两种归一化次序下的单精度累计误差">
    <b>每个值都是 (16, 1)，每个分数都是 0</b>
    <div class="bar"><button v-for="s in [37,1000,1024,3001]" :key="s" :aria-pressed="n===s" @click="n=s">{{s}} 项</button></div>
    <div class="stack">
    <div class="band"><small>单项概率 w</small><span>{{fmt(result.w)}}</span></div>
    <div class="band"><small>w × 项数，用较高精度相乘</small><span>{{fmt(n*result.w)}}</span></div>
    <div class="band"><small>逐项单精度相加</small><b>{{fmt(result.y)}}</b></div>
    </div>
    <div class="result" aria-live="polite">完整表版模拟 ({{fmt(16*result.y)}}, {{fmt(result.y)}})<br>最后归一化 (16, 1)<br>首项绝对误差 {{Math.abs(16*result.y-16).toExponential(3)}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
