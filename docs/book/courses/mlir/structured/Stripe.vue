<script setup>
import {computed, ref} from 'vue'
const q = ref(1)
const step = ref(2)
const col = computed(() => q.value * step.value)
const source = [0,1,2,3,4,10,11,12,13,14]
const dest = computed(() => source.map((v,i) =>
  i < 5 && i % step.value === 0 && i / step.value < 3 ? v+10 : v))
</script>

<template>
  <section class="bench" aria-label="从第二行抽取三项写到第一行">
    <div class="bar">列步长
      <button v-for="s in [1,2]" :key="s" :aria-pressed="step===s" @click="step=s">{{s}}</button>
    </div>
    <small>旧张量 X · 第 1 行读取</small>
    <div class="cells">
      <div v-for="(x,k) in source" :key="k" :class="{hit:k===col+5}">{{x}}</div>
    </div>
    <div class="bar">切片 q
      <button v-for="i in [0,1,2]" :key="i" :aria-pressed="q===i" @click="q=i">{{i}}</button>
    </div>
    <small>新张量 Y · 第 0 行写入，着色的三格取自 X 的第 1 行</small>
    <div class="cells">
      <div v-for="(x,k) in dest" :key="k" :class="{hit:k===col, write:source[k]!==x}">{{x}}</div>
    </div>
    <div class="result mono" aria-live="polite">X[1,{{col}}] → v[{{q}}] → Y[0,{{col}}] = {{10+col}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.cells {display:grid;grid-template-columns:repeat(5,1fr);gap:4px;margin:.4rem 0}
.cells div {border:2px solid transparent;background:var(--vp-c-bg);text-align:center;border-radius:6px;padding:.2rem}
.cells .write {background:var(--vp-c-brand-soft); color:var(--tone)}
.cells .hit {border-color:var(--tone);font-weight:bold}
</style>
