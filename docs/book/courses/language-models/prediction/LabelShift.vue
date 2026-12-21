<script setup>
import { computed, ref } from 'vue'
import '../experts/figures.css'
const t = [...'始下雨了止']
const row = ref(1)
const extra = computed(()=>row.value<3)
</script>

<template>
  <figure class="exp-figure shift">
    <strong>固定主干行号，对齐两种预测</strong>
    <div class="controls">
      <button v-for="i in [0,1,2,3]" :key="i" :aria-pressed="row===i" @click="row=i">第 {{i}} 行</button>
    </div>
    <div class="strip">
      <div v-for="(s,i) in t" :key="i" :class="['tile',{on:i<=row,near:i===row+1}]">{{i}}<br><b>{{s}}</b></div>
    </div>
    <div class="tile on">主干读到 {{t.slice(0,row+1).join(' ')}} → 得到 h<sub>{{row}}</sub></div>
    <div class="pair">
      <div class="tile">主干输出头<br>↓<br>预测「{{t[row+1]}}」</div>
      <div v-if="extra" class="tile near">另取真实「{{t[row+1]}}」<br>与 h<sub>{{row}}</sub> 拼接<br>↓<br>投影和因果块<br>↓<br>预测「{{t[row+2]}}」</div>
      <div v-else class="tile">没有再下一项<br>跳过辅助行</div>
    </div>
    <div class="summary" aria-live="polite">{{extra?'辅助块可读 '+(row+1)+' 行。它已知「'+t[row+1]+'」，还看不到「'+t[row+2]+'」。':'主干仍要预测「止」。本条短报只有三行辅助损失。'}}</div>
    <figcaption>高亮的下一项来自原文。即使主干预测错误，教师强制仍用原文构造辅助输入。</figcaption>
  </figure>
</template>

<style scoped>
.strip {grid-template-columns:repeat(5,1fr)}
.shift .strip .tile b {font-size:1.15rem}
.shift>.tile {text-align:center}
</style>
