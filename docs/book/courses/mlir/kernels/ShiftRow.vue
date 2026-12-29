<script setup>
import {ref,computed} from 'vue'
const top=ref(1000), mode=ref(0)
const labels=['不平移','固定减 1000','减行最大值']
const c=computed(()=>[0,1000,top.value][mode.value])
const exp=computed(()=>[0,1,2].map(j=>Math.fround(Math.exp(top.value-j-c.value))))
const d=computed(()=>exp.value.reduce((a,b)=>Math.fround(a+b),0))
function f(x){return !Number.isFinite(x)?'溢出':Number(x.toPrecision(4))}
</script>

<template>
  <section class="bench device-plot domain study" aria-label="分数整体平移时三种指数计算的范围">
    <div class="cap"><b>三项分数，邻项相差 1</b><small>单精度示意</small></div>
    <div class="bar"><button v-for="x in [1000,2,-1000]" :key="x" :aria-pressed="top===x" @click="top=x">最大 {{x}}</button></div>
    <div class="bar"><button v-for="(label,i) in labels" :key="i" :aria-pressed="mode===i" @click="mode=i">{{label}}</button></div>
    <div class="cells"><div v-for="(x,j) in exp" :key="j" :class="Number.isFinite(x)&&x>0?'on':'edge'">{{top-j}}<small>指数 {{f(x)}}</small><div class="track"><div :style="{width:(d>0 && isFinite(d)?100*x/d:0)+'%'}"/></div>{{isFinite(x/d)?f(Math.fround(x/d)):'无效'}}</div></div>
    <div class="result" aria-live="polite">平移量 {{c}}，分母 {{f(d)}}。{{d===0?'三个分子全变成了零。':!isFinite(d)?'分子和分母都已溢出。':'底行是各项的概率。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
