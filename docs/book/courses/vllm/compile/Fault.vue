<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const index = ref(2)
const picks = ['原样读取', '写回 A 的副本', '换成 B 的前缀']
const wrong = computed(() => index.value === 2)
const scores = computed(() => wrong.value ? [24.125, 18.125, 24.125] : [29.75, 26.375, 18.5])
</script>

<template>
<figure class="ve vc" data-demo="Fault">
  <div class="controls" role="group" aria-label="重放前写入页 1 的历史">
    <button v-for="(s,j) in picks" :key="s" @click="index=j" :aria-pressed="index===j">{{s}}</button>
  </div>
  <div class="box">
    <strong>新请求命中 A 的 16 项前缀</strong>
    <div class="grid">
      <div class="lane" :class="wrong?'warn':'safe'">页 1 · 读取位置 0–15<span class="metric">{{wrong?'B 的历史':'A 的历史'}}</span></div>
      <div class="lane">页 3 · 写入位置 16<span class="metric">输入 6602</span></div>
    </div>
    <div class="tags"><span class="chip">命中 16</span><span class="chip">FULL × 1</span><span class="chip">引擎返回 11</span></div>
  </div>
  <div aria-live="polite">
    <div class="ranking">
      <div v-for="(id,i) in [11,323,220]" :key="id" :class="{lead:scores[i]===scores[0]}">
        编号 {{id}}<b>{{scores[i].toFixed(3)}}</b>
      </div>
    </div>
    <div class="lane bottom" :class="wrong?'warn':'safe'">
      <strong>最高分集合 {{wrong?'{11, 220}':'{11}'}} · 前两名间隔 {{wrong?'0':'3.375'}}</strong>
      <div>相对 A 原解码，改变 {{wrong?151427:0}} 项分数</div>
      <div>总变差距离 {{wrong?'0.577275':'0'}}</div>
    </div>
  </div>
  <figcaption>三列的位置保持不变，绿色标记全词表最高分。切换页 1 的内容，观察返回的编号能否反映名次变化。</figcaption>
</figure>
</template>

<style scoped>
.ranking {margin-top:12px;display:grid;grid-template-columns:repeat(3,1fr);gap:5px;text-align:center;}
.ranking div {padding:4px 0;border:1px solid var(--edge);border-radius:8px;}
.ranking b {display:block;font-size:16px;}
.ranking .lead {color:var(--teal);border-color:currentColor;background:color-mix(in srgb,currentColor 7%,transparent);}
@media(max-width:440px){.ranking{font-size:12px;}.ranking b{font-size:14px;}}
</style>
