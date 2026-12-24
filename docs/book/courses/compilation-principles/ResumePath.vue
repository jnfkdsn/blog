<script setup>
import { computed, ref } from 'vue'
const batch = ref('A'), restart = ref(true)
const score = computed(() => ({ A:-3.5, B:0.5, D:0 })[batch.value])
const negative = computed(() => score.value < 0)
const repeated = computed(() => negative.value && restart.value)
</script>

<template>
  <figure class="resume">
    <div class="pick" role="group" aria-label="输入批次">
      <button v-for="key in ['A','B','D']" :key="key"
        :aria-pressed="batch===key" @click="batch=key">输入 {{ key }}</button>
    </div>
    <div class="pick" role="group" aria-label="负数路径的恢复方式">
      <button :aria-pressed="restart" @click="restart=true">遇负数从头重跑</button>
      <button :aria-pressed="!restart" @click="restart=false">接着执行返回</button>
    </div>
    <div aria-live="polite">
      <ol>
        <li>计算 t 和 y，右下角原始分数为 <b>{{ score }}</b></li>
        <li>追加一次 scored</li>
        <li>{{ negative ? '负数，转回 Python' : '非负，直接返回' }}</li>
        <li v-if="repeated" class="error">重新计算，再追加一次 scored</li>
      </ol>
      <div class="report">
        <div>返回值 <b>{{ negative ? '(y, t)' : '(y, None)' }}</b></div>
        <div>新增记录 <b>{{ repeated ? 'scored, scored' : 'scored' }}</b></div>
      </div>
      <figcaption :class="{error:repeated}">{{ repeated ? '返回值相同，记录比原程序多一条。' : negative ? '从返回处接续，两个结果和记录都正确。' : '没有进入负数路径，恢复方式不影响这次调用。' }}</figcaption>
    </div>
  </figure>
</template>

<style scoped>
.resume { --ink:#126460; --tile:#d2eee9; margin:24px 0; border:1px solid var(--vp-c-divider); border-radius:14px; padding:16px 10px; background:var(--vp-c-bg-soft); font-size:15px; line-height:1.65 }
:global(.dark .resume) { --tile:#144842; --ink:#99f6e4 }
.pick,.report { display:flex; flex-wrap:wrap; justify-content:center; gap:8px; margin:0 auto 10px }
.pick button { background:var(--vp-c-bg); padding:6px 10px; border-radius:7px; font-size:14px; border:1px solid var(--vp-c-divider); min-height:38px }
.pick button[aria-pressed=true] { background:var(--tile); color:var(--ink); border-color:var(--ink); font-weight:600 }
.pick button:focus-visible { outline:2px solid var(--vp-c-brand-1) }
.resume ol { max-width:365px; margin:16px auto; padding-left:28px }
.resume li::marker { color:var(--ink); font-weight:600 }
.report div { background:var(--vp-c-bg); border-radius:6px; padding:6px 10px }
.report b { display:block; color:var(--ink); text-align:center }
figcaption { text-align:center; font-size:14px }
.error { color:var(--vp-c-danger-1); font-weight:600 }
@media(max-width:420px){ .pick button, .report div { font-size:13px; padding:6px 7px } .resume { font-size:14px } }
</style>
