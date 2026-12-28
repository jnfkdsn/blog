<script setup>
import { ref, computed } from 'vue'
const n=ref(10)
const heads=computed(()=>Array.from({length:Math.ceil(n.value/4)+1},(_,t)=>4*t))
</script>

<template>
  <section class="bench" aria-label="循环头同时接收位置 i 和已覆盖数 s">
    <strong>循环头同时接收位置 i 和已覆盖数 s</strong>
    <div class="bar"><label>长度 n = {{n}} <input v-model.number="n" min="0" max="13" type="range"></label></div>
    <div class="trace mono" v-for="i in heads" :key="i">
      <span>({{i}}, {{Math.min(n,i)}})</span>
      <span v-if="i<n"><i :style="{width:(25*Math.min(4,n-i))+'%'}"></i></span>
      <span v-else>退出</span>
      <b>{{i<n?'取 '+Math.min(4,n-i)+' 项':'返回 '+n}}</b>
    </div>
    <div class="result" aria-live="polite">末次判断 i = {{heads.at(-1)}}，s = {{n}}。<small>每条满宽横条表示这一轮新增 4 项。</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.trace{display:grid;grid-template-columns:5.1rem 1fr 4.6rem;gap:.45rem;align-items:center;padding:.25rem 0}
.trace span:nth-child(2){background:var(--vp-c-bg);text-align:center}
.trace i{display:block;height:12px;background:var(--tone);border-radius:4px}
.trace b{text-align:right}
</style>
