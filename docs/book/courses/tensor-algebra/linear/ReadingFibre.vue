<script setup>
import { computed, ref } from 'vue'
import '../unit.css'
const x = ref([5, 0, 7])
const last = ref(7)
const f = [2, 0, 2]
const y = computed(() => [7, 5, last.value])
const err = computed(() => f.map((i,e) => x.value[i] !== y.value[e]))
</script>

<template>
  <figure class="ta-figure">
    <figcaption>一份记录有多少种解释？</figcaption>
    <div class="ta-bar">
      <button v-for="(n,i) in [7,8]" :key="i" :aria-pressed="last===n" @click="last=n">记录{{ i ? '乙' : '甲' }} · 7, 5, {{ n }}</button>
      <button @click="x=[5,0,7]">还原输入</button>
    </div>
    <label v-for="(_,i) in x" :key="i">
      <span>输入 {{ i }}</span><input type="range" v-model.number="x[i]" min="0" max="10">
      <b>{{ x[i] }}</b><small>{{ ['读一次','漏读','读两次'][i] }}</small>
    </label>
    <div class="pair">
      <small>位置</small><small v-for="i in 3" :key="i">读数 {{ i-1 }}</small>
      <span>来源</span><span v-for="(i,e) in f" :key="e">输入 {{ i }}</span>
      <span>试读</span><b v-for="(i,e) in f" :key="e" class="ta-cell" :class="err[e]?'ta-alt':'ta-hit'">{{ x[i] }} {{ err[e]?'≠':'=' }}</b>
      <span>记录</span><b v-for="(v,e) in y" :key="e">{{ v }}</b>
    </div>
    <div class="ta-note" aria-live="polite">
      {{ last===8 ? '输入 2 同时决定首尾两项。把它改成 8，第一项又会不符。' :
         err.some(Boolean) ? '要吻合记录甲，输入 0 必须是 5，输入 2 必须是 7。' :
         '三项都吻合。继续移动输入 1，所有读数都保持不变。' }}
    </div>
  </figure>
</template>

<style scoped>
label {display:grid;grid-template-columns:3.2em 1fr 2em 4em;gap:6px;align-items:center;min-height:38px}
input {width:100%;min-width:0;accent-color:var(--ta-accent)}
.pair {display:grid;grid-template-columns:3em repeat(3,1fr);align-items:center;text-align:center;gap:7px;margin-top:12px}
</style>
