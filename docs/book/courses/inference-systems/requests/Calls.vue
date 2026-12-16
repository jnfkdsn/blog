<script setup>
import {ref} from 'vue'
const round = ref(2)
const turns = [
  ['读甲的提示','甲的第 1 项','乙还没到'],
  ['接着读甲的第 1 项，同时读乙的提示','甲的第 2 项、乙的第 1 项','乙达到上限，退出'],
  ['接着读甲的第 2 项','甲的第 3 项','甲达到上限，退出']
]
</script>
<template>
<figure class="flow">
  <div class="axis"><span>按请求读</span>
    <button type="button" v-for="n in 3" :key="n" @click="round=n" :aria-pressed="round===n">调用 {{ n }}</button>
  </div>
  <div class="axis"><b>甲</b><span v-for="n in 3" :key="n" :class="{hit:round===n}">第 {{ n }} 项</span></div>
  <div class="axis"><b>乙</b><span>未到</span><span :class="{hit:round===2}">第 1 项</span><span>结束</span></div>
  <div class="focus" aria-live="polite">
    <b>调用 {{ round }} 的输入</b><div>{{ turns[round-1][0] }}</div>
    <b>用分数选出</b><div>{{ turns[round-1][1] }}</div>
    <small>{{ turns[round-1][2] }}</small>
  </div>
  <figcaption>切换上方三次调用，沿列看谁共用了一次前向。这里假定每次选择后立即交付一项。</figcaption>
</figure>
</template>
<style scoped>
.flow{margin:1.4rem 0;font-size:14px;line-height:1.65}
.axis{display:grid;grid-template-columns:1.2fr repeat(3,1fr);gap:4px;text-align:center;margin-bottom:5px;align-items:center}
.axis>*{padding:7px 0;border-radius:7px}
.axis button{border:1px solid var(--vp-c-divider);font-weight:600}
.axis button[aria-pressed=true]{background:var(--vp-c-brand-3);color:white}
.axis .hit{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);font-weight:bold}
.focus{margin-top:12px;border-left:3px solid var(--vp-c-brand-2);padding:12px 14px;background:var(--vp-c-bg-soft);display:grid;grid-template-columns:auto 1fr;gap:6px 14px}
.focus small{grid-column:1/-1;font-size:13px;color:var(--vp-c-text-2)}
figcaption{margin:8px 0;color:var(--vp-c-text-2);font-size:13px}
@media(max-width:450px){.axis{font-size:12px}.focus{display:block}.focus div{margin-bottom:5px}}
</style>
