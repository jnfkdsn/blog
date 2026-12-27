<script setup>
import { ref, computed } from 'vue'
const a=ref(3)
const rows=[['i1',['c']],['range',['v']],['tuple<>',[]],['pair',['p₀','p₁']],['index',['k']]]
const start=computed(()=>rows.slice(0,a.value).flatMap(r=>r[1]).length)
const n=computed(()=>rows[a.value][1].length)
</script>

<template>
  <section class="bench">
    <small>原签名 · 选择一个形参</small>
    <div class="bar"><button v-for="(r,i) in rows" :key="i" :aria-pressed="a===i" @click="a=i">{{i}} · {{r[0]}}</button></div>
    <small>新签名 · 槽号和参数</small>
    <div class="bar"><span v-for="(s,i) in rows.flatMap(r=>r[1])" :key="s" :class="{hit:i>=start && i<start+n}">{{i}} · {{s}}</span></div>
    <div class="result" aria-live="polite">前面占用 {{start}} 项。<b>{{ n ? '取 ['+start+', '+(start+n)+')' : '本项不占位置' }}</b><br>{{ n ? '下一个起点是 '+(start+n)+'。' : '下一项可以从位置 '+start+' 开始。' }}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
span{padding:.36rem .5rem;border-radius:6px;background:var(--vp-c-bg)}.hit{outline:2px solid var(--tone);color:var(--tone)}
</style>
