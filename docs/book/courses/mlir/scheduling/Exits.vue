<script setup>
import { ref } from 'vue'
const both=ref(true)
const path=ref('Z')
</script>

<template>
  <section class="bench" aria-label="沿返回值追踪矩阵乘法">
    <strong>沿返回值追踪矩阵乘法</strong>
    <div class="bar"><button v-for="x in ['both','last']" :key="x" :aria-pressed="both===(x==='both')" @click="both=x==='both'; path='Z'">@{{x}}</button></div>
    <div class="flow">
      <div v-if="both" :class="{pick:path==='C'}">
        <button :aria-pressed="path==='C'" @click="path='C'">追踪 C</button>
        <p class="mono">return %4<br>↑ linalg.matmul<br>↑ A, B, D</p><small>循环外，完整结果</small>
      </div>
      <div :class="{pick:path==='Z'}">
        <button :aria-pressed="path==='Z'" @click="path='Z'">追踪 Z</button>
        <p class="mono">return {{both?'%6':'%5'}}<br>↑ scf.for × 2 层<br>↑ insert_slice<br>↑ generic 加偏置<br>↑ linalg.matmul</p><small>循环内，局部结果</small>
      </div>
    </div><div class="result" aria-live="polite">{{path==='C'?'去掉循环外的乘法就须另找 C 的来源。':'每块先归约，再加偏置。'}} 这份函数里有 {{both?2:1}} 处静态矩阵乘法。</div>
  </section>
</template>

<style scoped>
@import './board.css';
.bench p{margin:.6rem 0}
</style>
