<script setup>
import { computed,ref } from 'vue'
import '../gpu/panels.css'
const count=ref(3), row=ref(0), wait=ref(false)
const t=computed(()=>6+row.value)
const want=computed(()=>Array.from({length:5},(_,j)=>t.value-4+j))
const slots=computed(()=>{
  const ring=[5,1,2,3,4]
  if(!wait.value) for(let j=0;j<count.value;j++)ring[(6+j)%5]=6+j
  return ring
})
const lost=computed(()=>want.value.filter(j=>j<6&&slots.value[j%5]!==j))
function size(n){count.value=n;row.value=0}
</script>
<template>
<figure class="ker ring">
<div class="panel">
  <div class="top">窗口宽 5，已有位置 0 到 5<span class="label">本批从 6 开始</span></div>
  <div class="options"><button v-for="n in [1,3,7]" :key="n" @click="size(n)" :aria-pressed="count===n">追加 {{n}} 行</button></div>
  <div class="options"><button :aria-pressed="!wait" @click="wait=false">先覆盖再读</button><button :aria-pressed="wait" @click="wait=true">读取后再提交</button></div>
  <div class="note">查询开始时，各槽里存放的位置</div>
  <div class="cells"><div v-for="(v,i) of slots" :key="i" :class="{risk:lost.includes([5,1,2,3,4][i])}">槽 {{i}}<b>{{v}}</b></div></div>
  <label class="line">查询 {{t}}<input type="range" min="0" :max="count-1" :disabled="count===1" v-model.number="row"></label>
  <div class="cells"><div v-for="j in want" :key="j" :class="{risk:lost.includes(j)}"><b>{{j}}</b>{{j>=6?'新行':lost.includes(j)?'丢失':'槽 '+j%5}}</div></div>
  <div class="answer" aria-live="polite">{{lost.length?'已覆盖旧位置 '+lost.join('、')+'，本行缺少输入。':'本行所需的五项都能取得。'}} 可见的完整压缩组数为 {{ Math.floor((t+1)/4) }}。</div>
</div>
<figcaption>下排是当前查询所需的位置。新增行从独立输入读取。切换提交顺序后，查看同一查询还能读到哪些旧行。</figcaption>
</figure>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:4px}
.cells div{background:var(--vp-c-bg-soft);border-radius:5px;text-align:center;font-size:12px;padding:6px 0}
.cells b{display:block;font-size:16px}
.cells .risk{background:var(--warm);color:var(--amber)}
</style>
