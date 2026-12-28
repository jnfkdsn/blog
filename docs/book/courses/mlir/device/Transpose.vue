<script setup>
import { ref, computed } from 'vue'
const u=ref(1)
const v=ref(2)
const pitch=ref(32)
const bank = t => (t*pitch.value+u.value)%32
const banks=computed(()=>new Set(Array.from({length:32},(_,t)=>bank(t))).size)
</script>

<template>
  <section class="bench device-plot" aria-label="转置一块数据，改变行距">
    <strong>转置一块数据，改变行距</strong>
    <small>在 4 × 4 小图中选输出坐标。数字按输入行主序编号。</small>
    <div class="cells" style="--n:2">
      <div>共享区 S<div class="cells block4" style="--n:4"><span v-for="k in 16" :key="k" class="slot" :class="{on:k-1===v*4+u}">{{k-1}}</span></div></div>
      <div>输出块<div class="cells block4" style="--n:4"><button v-for="k in 16" :key="k" class="slot" :aria-pressed="k-1===u*4+v" @click="u=Math.floor((k-1)/4);v=(k-1)%4">{{(k-1)%4*4+Math.floor((k-1)/4)}}</button></div></div>
    </div>
    <div aria-live="polite">线程 ({{v}},{{u}}) 写 S[{{v}},{{u}}]，由 ({{u}},{{v}}) 读出。</div>
    <div class="bar">扩大到 32 列，行距 <button v-for="p in [32,33,34]" :key="p" :aria-pressed="p===pitch" @click="pitch=p">{{p}}</button></div>
    <small>依次列出固定 u = {{u}} 时，v 从 0 到 31 对应的存储体。</small>
    <div class="cells" style="--n:8"><span v-for="k in 32" :key="k" class="slot" :class="{on:bank(k-1)===bank(v)}">{{bank(k-1)}}</span></div>
    <div class="result" aria-live="polite">共用到 {{banks}} 个存储体。高亮的 {{32/banks}} 个线程访问同一存储体的不同字。</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
