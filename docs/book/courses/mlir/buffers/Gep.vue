<script setup>
import { ref, computed } from 'vue'
const i=ref(1),j=ref(2)
const rest=computed(()=>8*i.value+2*j.value)
</script>

<template>
  <section class="bench" aria-label="两次 GEP 分别移动多少字节">
    <strong>两次 GEP 分别移动多少字节</strong>
    <div class="bar">行 <button v-for="r in [0,1]" :key="r" :aria-pressed="r===i" @click="i=r">{{r}}</button></div>
    <div class="bar">列 <button v-for="c in [0,1,2]" :key="c" :aria-pressed="c===j" @click="j=c">{{c}}</button></div>
    <div class="track"><span v-for="k in 16" :key="k" :class="{first:k<3,second:k>=3&&k<3+rest,here:k===3+rest}"></span></div>
    <small>每格 4 字节。从左起先跳过偏移，再按坐标前移，边框标记读取处。</small>
    <div class="flow">
      <div>第一段<br><b>2 × 4 = 8 字节</b></div>
      <div>第二段<br><b>{{rest}} × 4 = {{rest*4}} 字节</b></div>
    </div>
    <div class="result" aria-live="polite">从 aligned 前移 <b>{{(2+rest)*4}} 字节</b>，加载第 {{2+rest}} 格。</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.track{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin:1rem 0}
.track span{height:1.8rem;background:var(--vp-c-bg);border:1px solid var(--vp-c-divider);border-radius:2px}
.track .first{background:var(--tone)}
.track .second{background:var(--vp-c-brand-soft);border-color:var(--tone)}
.track .here{border:3px solid var(--vp-c-text-1)}
</style>
