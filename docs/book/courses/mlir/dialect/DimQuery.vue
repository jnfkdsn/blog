<script setup>
import { computed, ref } from 'vue'
const fixed=ref(false)
const dim=ref(0)
const shape=computed(()=>fixed.value?[0,4]:[null,4])
const size=computed(()=>shape.value[dim.value])
</script>

<template>
<section class="bench" aria-label="按维查询输出大小">
  <div class="bar"><button v-for="(s,i) in ['? × 4','0 × 4']" :key="s" :aria-pressed="fixed===!!i" @click="fixed=!!i">{{s}}</button></div>
  <div class="bar">查询 <button v-for="(s,i) in ['行数','列数']" :key="s" :aria-pressed="dim===i" @click="dim=i">{{s}}</button></div>
  <div class="flow"><div v-for="(v,i) in shape" :key="i" :class="{selected:i===dim}">
    <small>第 {{i}} 维 · {{v===null?'SSA 值':'属性'}}</small>
    <span class="mono">{{v===null?'tensor.dim %x, %c0':v+' : index'}}</span></div>
  </div>
  <div class="result" aria-live="polite">返回 index 值时，{{size===null?'可直接交出对输入的查询结果。':'用属性生成整数常量 '+size+'，无需读取输入。'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.flow>div.selected{border-color:var(--tone);color:var(--tone)}
</style>
