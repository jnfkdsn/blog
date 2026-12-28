<script setup>
import { ref, computed } from 'vue'
const a=ref(2), s=ref(4), t=ref(1)
const correct=computed(()=>(17+Math.imul(a.value,s.value)-t.value)|0)
const fault=computed(()=>(17+Math.imul(a.value-1,t.value))|0)
const diff=computed(()=>a.value*(s.value-t.value))
</script>

<template>
  <section class="bench device-plot" aria-label="步幅不同，一定能测出差错吗">
    <strong>步幅不同，一定能测出差错吗</strong>
    <div class="bar">第一段步数<button v-for="n in [0,2,-2147483648]" :key="n" :aria-pressed="a===n" @click="a=n">{{n}}</button></div>
    <div class="line"><label>跨度 s = {{s}}<input type="range" min="1" max="4" v-model.number="s"></label></div>
    <div class="line"><label>跨度 t = {{t}}<input type="range" min="1" max="4" v-model.number="t"></label></div>
    <small>起点 17，第二段固定退一步。低 32 位按有符号数显示。</small>
    <div class="flow"><div>原式<br><b>{{correct}}</b></div><div>合并步数<br><b>{{fault}}</b></div></div>
    <div class="result" aria-live="polite">整数差 a(s − t) = {{diff}}<br>{{correct!==fault?'低 32 位不同':diff===0?'两式在整数上已经相等':'差为 2³² 的非零倍数，低 32 位相同'}}</div>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
