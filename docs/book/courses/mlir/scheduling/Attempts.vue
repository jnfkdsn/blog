<script setup>
import { ref } from 'vue'
const strategy=ref(1), phase=ref(2)
const labels=['传播','抑制','备选']
const states=[
 ['原函数','原函数已分块 2×3','向外报错','无可用候选'],
 ['原函数','原函数已分块 2×3','保留成功的第一步','交付 2×3'],
 ['原函数','副本一已分块 2×3','丢弃副本一','在新副本上做 1×5 并提交']
]
</script>

<template>
  <section class="bench" aria-label="第二步被拒后，哪份程序还在">
    <strong>第二步被拒后，哪份程序还在</strong>
    <div class="bar"><button v-for="(s,i) in labels" :key="i" :aria-pressed="strategy===i" @click="strategy=i">{{s}}</button></div>
    <div class="bar"><label>进度 <input type="range" v-model.number="phase" min="0" max="3"> {{['开始','成功一次','拒绝乘法','结束'][phase]}}</label></div>
    <div class="steps"><div v-for="(s,i) in states[strategy]" :key="s" :class="i===phase?'pick':''"><small>第 {{i}} 步</small>{{i>phase?'…':s}}</div></div>
    <div class="result" aria-live="polite">{{phase<2?'第一条路线尝试用 2×3 处理乘二。':strategy===2?'第二条路线拿到原函数的新副本。':strategy===1?'没有撤销已完成的分块。':'无法继续使用本次调度的结果。'}}</div>
  </section>
</template>

<style scoped>
@import './board.css';
.steps{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.38rem}.steps div{padding:.5rem;border:1px solid var(--vp-c-divider);border-radius:6px}.steps .pick{border-color:var(--tone)}
</style>
