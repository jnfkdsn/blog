<script setup>
import { ref, computed } from 'vue'
const choice=ref(0)
const steps=[
['记录起点','my.limit','尚无替换','空'],
['尝试生成','my.limit + my.opaque_clamp','临时指向 opaque 结果','try limit → opaque_clamp'],
['子操作失败，撤销','my.limit','恢复到起点','try limit → opaque_clamp'],
['改走直接路径','my.limit + arith 运算','临时指向 minsi 结果','两次 try'],
['应用改写','只剩 arith 运算','读取已接到 minsi','两次 try，四次 insert']
]
</script>

<template>
  <section class="bench">
    <small>try 路径 · 只画 limit 子树，省略读取与返回</small>
    <div class="bar"><button v-for="(s,i) in steps" :key="s[0]" :aria-pressed="choice===i" @click="choice=i">{{i+1}} {{s[0]}}</button></div>
    <div class="flow"><div v-for="(s,i) in ['相关操作','替换关系']" :key="s"><small>{{s}}</small><b>{{steps[choice][i+1]}}</b></div></div>
    <div class="result" aria-live="polite">外部记录 · {{steps[choice][3]}}<small>{{choice===2?'回退没有撤回已经打印的第一行。':'insert 由监听器记录。'}}</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
