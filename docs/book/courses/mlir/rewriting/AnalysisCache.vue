<script setup>
import { computed, ref } from 'vue'
const mode = ref(1)
const labels = ['只读','删除，允许失效','删除，误报保留']
const actual = computed(() => mode.value===0 ? 2 : 1)
const cached = computed(() => mode.value===1 ? 1 : 2)
const explain = computed(() => [
  '第一次数出的 2 仍然有效，第二次直接使用。',
  '中间 Pass 没有声明保留。第二次请求重新扫描，数到一条加法。',
  '旧结果被保留。第二次虽然命中，独立审计却会报错。'
][mode.value])
</script>

<template>
<div class="bench">
    <small>两次审计之间的动作</small>
    <div class="bar"><button v-for="(s,i) of labels" :key="s" @click="mode=i" :aria-pressed="mode===i">{{s}}</button></div>
    <div aria-live="polite">
      <div class="flow">
        <div><small>第一次审计</small><b>建立缓存 2</b></div>
        <div><small>Pass 结束后</small>实际 {{actual}}<br>缓存 {{mode===1?'空':2}}</div>
        <div><small>第二次审计</small><b>{{mode===1?'构造':'命中'}} {{cached}}</b><br>另算 {{actual}}</div>
      </div>
      <div class="result">{{ explain }}</div>
    </div>
  </div>
</template>

<style scoped>
@import './workbench.css';

</style>
