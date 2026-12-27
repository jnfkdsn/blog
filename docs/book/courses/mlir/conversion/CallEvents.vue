<script setup>
import { ref, computed } from 'vue'
const x=ref(120), flag=ref(0)
const value=computed(()=>Math.min(100,Math.max(0,x.value)))
const y=computed(()=>flag.value?Math.min(7,value.value):value.value)
const before=computed(()=>[x.value,...(flag.value?[value.value]:[])])
</script>

<template>
  <section class="bench">
    <small>上界 100 · 运行时原样返回整数</small>
    <div class="bar"><label>x = {{x}}<input type="range" min="95" max="120" v-model.number="x" /></label></div>
    <div class="bar"><button v-for="f in [0,1,2,-2]" :key="f" :aria-pressed="flag===f" @click="flag=f">flag = {{f}}</button></div>
    <div class="flow"><div v-for="mode in [0,1]" :key="mode">{{mode?'错误地固定为真':'源程序'}}<br>返回 {{y}}<br><b>[{{[...before,mode||y<100?y:404].join(', ')}}]</b></div></div>
    <div class="result" aria-live="polite">{{y===100?'最后一次记录不同。只查返回值将漏检。':'本次输入不能揭露错误。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
