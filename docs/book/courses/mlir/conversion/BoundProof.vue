<script setup>
import { ref, computed } from 'vue'
const modes=['上界 99','上界 100','去掉内层限幅']
const i=ref(0), c=ref(false)
const a=computed(()=>i.value===1?100:99)
const v=computed(()=>c.value&&i.value!==2?7:a.value)
</script>

<template>
  <section class="bench">
    <small>固定 x = 120。实调使用原样返回参数的 outside。</small>
    <div class="bar"><button v-for="(label,k) in modes" :key="k" :aria-pressed="i===k" @click="i=k">{{label}}</button></div>
    <div class="bar"><label><input v-model="c" type="checkbox">本次执行真分支</label></div>
    <div class="flow"><div :class="{on:c}">真边<br><b>{{i===2?'any':'below'}}</b></div><div :class="{on:!c}">假边<br><b>{{i===1?'any':'below'}}</b></div></div>
    <div aria-live="polite" class="result">编译时 · {{i===0?'两边都是 below，比较恒真':'合流为 any，保留比较'}}<br>本次返回 {{v}}，事件 [120, {{c?a+', ':''}}{{v<100?v:404}}]<small>选择执行路径只改变本次观察。编译时两条路径都可能到达。</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.on{outline:2px solid var(--tone)}
</style>
