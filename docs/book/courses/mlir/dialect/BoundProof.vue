<script setup>
import { computed, ref } from 'vue'
const top=ref(100)
const mode=ref(1)
const x=ref(100)
const bound=computed(()=>mode.value===0?null:top.value-(mode.value===2?1:0))
const replace=computed(()=>bound.value!==null && bound.value<100)
const val=computed(()=>Math.min(top.value,Math.max(-4,x.value)))
const refval=computed(()=>Number(val.value<100))
const actual=computed(()=>replace.value?1:refval.value)
</script>

<template>
<section class="bench" aria-label="区间证明与实际执行">
  <div class="bar">真实上端 <button v-for="h in [99,100]" :key="h" @click="top=h" :aria-pressed="top===h">{{h}}</button></div>
  <div class="bar"><button v-for="(m,i) in ['缺少模型','准确模型','错误模型']" :key="m" @click="mode=i" :aria-pressed="mode===i">{{m}}</button></div>
  <div class="flow">
    <div><small>编译时 · 查询结果</small>上界 {{bound ?? '未知'}}</div>
    <div><small>编译时 · slt 100</small><b>{{replace?'替换为真':'保留比较'}}</b></div>
  </div>
  <div class="bar">运行时 x <button v-for="v in [98,99,100,101]" :key="v" @click="x=v" :aria-pressed="x===v">{{v}}</button></div>
  <div aria-live="polite" class="result">限幅结果 {{val}}，应返回 {{refval}}，编译后返回 <b>{{actual}}</b>。{{actual!==refval?'这个输入推翻了等价性。':mode===2?'此输入尚未暴露差异，错误的承诺仍然存在。':'该输入与参考结果一致。'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
