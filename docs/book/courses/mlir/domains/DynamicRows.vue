<script setup>
import {ref, computed} from 'vue'
const rows=ref(1)
const ok=computed(()=>rows.value===1||rows.value===2)
</script>

<template>
  <section class="bench device-plot domain" aria-label="合法调用与内部广播分支的不同条件">
    <div class="cap"><strong>传入 B 的行数</strong><small>固定 A 为 2 × 3</small></div>
    <div class="bar"><button v-for="n in [0,1,2,3]" :key="n" :aria-pressed="n===rows" @click="rows=n">{{n}} 行</button></div>
    <div class="stack">
      <div :class="ok?'hit':'edge'">入口允许 m = 1 或 m = 2　<strong>{{ok?'通过':'拒绝'}}</strong></div>
      <div :class="{on:ok}"><small>{{ok?'内部判断':'假如只判断是否单行，纸上推演'}}</small>m = 1 为 {{rows===1?'真，先扩展':'假，原样传入'}}。</div>
    </div>
    <div v-if="ok" class="pair">
      <div>准备好的 B<div class="cells"><span v-for="n in 6" :key="n" :class="{on:n>3&&rows===1}">{{10*(rows===1?1+(n-1)%3:n)}}</span></div></div>
      <div>逐点结果<div class="cells"><span v-for="n in 6" :key="n">{{10*(rows===1?1+(n-1)%3:n)+n}}</span></div></div>
    </div>
    <div class="result" aria-live="polite">{{['空表里连第 0 行也读不到。调用者先拒绝。','扩展后两行相同，接下来的加法按相同下标取数。','两行来自不同输入，合流后的形状与上一个分支相同。','前两行都能读取，第三行却无处对应。调用者先拒绝。'][rows]}}</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
