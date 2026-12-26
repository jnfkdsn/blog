<script setup>
import { computed, ref } from 'vue'
import '../gpu/panels.css'
const t=ref(7), swap=ref(false), physical=ref(false)
const scores=[0,7,1,5,2,5,3,9,50]
const table=computed(()=>swap.value?[0,2,1]:[2,0,1])
const ids=computed(()=>Array.from({length:t.value+1},(_,i)=>i)
  .sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,3))
const loc=i=>table.value[Math.floor(i/4)]*4+i%4
const ordered=computed(()=>physical.value?[...ids.value].sort((a,b)=>loc(a)-loc(b)):ids.value)
</script>
<template>
<figure class="ker slots">
<div class="panel">
  <div class="top">按内容选三个位置<span class="label">页宽 4</span></div>
  <label class="line">查询位置 {{t}}<input type="range" min="0" max="8" v-model.number="t"></label>
  <div class="scores">
    <template v-for="(label,k) in ['位置','分数']" :key="label">
      <span>{{label}}</span><b v-for="(s,i) in scores" :key="i" :class="{off:i>t,pick:ids.includes(i)}">{{k?s:i}}</b>
    </template>
  </div>
  <div class="note">高亮为入选位置，划线表示尚不可见。</div>
  <div class="options"><button :aria-pressed="swap" @click="swap=!swap">交换物理页 0 和 2</button><span>页表 [{{table.join(', ')}}]</span></div>
  <div class="options">
    <button :aria-pressed="!physical" @click="physical=false">按分数读</button>
    <button :aria-pressed="physical" @click="physical=true">按地址读</button>
  </div>
  <div class="routes" aria-live="polite">
    <div v-for="i in 3" :key="i">
      <template v-if="i<=ordered.length">位置 {{ordered[i-1]}}<b>槽 {{loc(ordered[i-1])}}</b></template>
      <template v-else>填充<b>−1</b></template>
    </div>
  </div>
  <div class="answer">主分数相同、值为位置编号时，输出为 {{(ids.reduce((a,b)=>a+b,0)/ids.length).toFixed(3)}}。</div>
</div>
<figcaption>交换页时同步移动数据并改写页表。把查询移到 1，查看短前缀的填充。移到 7，检查位置 3 和 5 同分时谁入选。</figcaption>
</figure>
</template>
<style scoped>
.scores{display:grid;grid-template-columns:auto repeat(9,1fr);gap:3px;text-align:center;align-items:center;font-size:12px}
.scores b{background:var(--vp-c-bg-soft);padding:.25em 0;border-radius:3px}
.scores .pick{background:var(--tile);color:var(--ac)}
.scores .off{color:var(--hint);text-decoration:line-through}
.routes{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
.routes>div{background:var(--vp-c-bg-soft);text-align:center;padding:6px 0;border-radius:5px}
.routes b{display:block;color:var(--ac)}
</style>
