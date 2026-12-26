<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {ref} from 'vue'
const expanded=ref(false)
const products=new Set([1,2,3,5,6,15])
</script>
<template>
  <StudyFigure label="哪些乘积由未知位引入">
    <div class="controls">
      <button :aria-pressed="!expanded" @click="expanded=false">只看实际乘积</button>
      <button :aria-pressed="expanded" @click="expanded=true">展开 ????</button>
    </div>
    <div>上方为乘积，下方为加一后模 16 的值。</div>
    <div class="grid">
      <div v-for="n in 16" :key="n" class="cell" :class="{active:products.has(n-1),bad:expanded&&n>=8&&n<16}">
        <span>{{n-1}}</span>
        <b>{{expanded||products.has(n-1)?n%16:'—'}}</b>
        <small>{{products.has(n-1)?'实':' '}}{{!products.has(n-1)&&expanded?(n>=8&&n<16?'拒':'补'):''}}</small>
      </div>
    </div>
    <div aria-live="polite" class="value">{{expanded?'新增的 7 到 14 会触发拒绝。':'实际六种乘积全部通过，包括 15。'}}</div>
    <div class="hint">“实”表示实际乘积。展开后增加的值中，“补”会通过检查，“拒”会触发拒绝。</div>
  </StudyFigure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:repeat(8,1fr);gap:4px;margin:12px 0}.cell{text-align:center;border:1px solid var(--line);background:var(--vp-c-bg);border-radius:6px;line-height:1.5;display:grid;padding:3px 0}
.cell b{border-top:1px solid var(--line)}.cell small{height:1.4em}.cell.bad{border-color:var(--accent);color:var(--accent)}
</style>
