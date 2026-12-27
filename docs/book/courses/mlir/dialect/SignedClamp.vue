<script setup>
import { computed, ref } from 'vue'
const x=ref(0)
const unsigned=ref(false)
const n=computed(()=>unsigned.value ? x.value>>>0 : x.value)
const lo=computed(()=>unsigned.value ? 4294967292 : -4)
const mid=computed(()=>Math.max(n.value,lo.value))
const out=computed(()=>Math.min(mid.value,7))
const correct=computed(()=>Math.min(7,Math.max(-4,x.value)))
</script>

<template>
<section class="bench" aria-label="按两种次序比较同一组位">
  <strong>同一组位 · 下界 −4，上界 7</strong>
  <div class="bar"><label>输入 {{ x }} <input type="range" min="-10" max="12" v-model.number="x"></label></div>
  <div class="bar"><button v-for="(name,i) in ['有符号比较','无符号比较']" :key="i" @click="unsigned=!!i" :aria-pressed="unsigned===!!i">{{name}}</button></div>
  <div class="flow mono">
    <div>max({{n}}, {{lo}})<br>→ <b>{{mid}}</b></div>
    <div>min({{mid}}, 7)<br>→ <b>{{out}}</b></div>
  </div>
  <div class="result" aria-live="polite">约定结果 {{correct}}。{{!unsigned?'两步都使用有符号次序。':correct===out?'这次恰好相同。把输入调到 0 再比较。':'两步取的是无符号次序，得到不同答案。'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
