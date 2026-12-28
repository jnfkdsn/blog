<script setup>
import { ref } from 'vue'
const choice = ref(1)
const variants = ['只返回 Z','返回 C、Z','独立目的']
</script>

<template>
  <section class="bench" aria-label="C 与 Z 的存储去向">
    <strong>C 与 Z 的存储去向</strong>
    <div class="bar"><button v-for="(label,k) in variants" :key="k" :aria-pressed="choice===k" @click="choice=k">{{label}}</button></div>
    <div class="flow">
      <div>输入 D（只读）<br><b>10</b><small>复制初值到第一块</small></div>
      <div>第一块<br><b>10 → 15{{choice===0?' → 19':''}}</b><small>{{choice===0?'加偏置后直接返回 Z':'保留 C'}}</small></div>
      <div v-if="choice">第二块<br><b>{{choice===1?'15 → 19':'写入 19'}}</b><small>{{choice===1?'先复制 C，再更新':'读第一块，直接写 Z'}}</small></div>
    </div>
    <div class="result" aria-live="polite">位置 (1,2)　分配 {{choice?2:1}} 次，复制 {{choice===1?2:1}} 次。<br>{{choice===2?'C 作为输入，Z 使用独立目的。':'偏置加法从自己的目的缓冲读取初值。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
