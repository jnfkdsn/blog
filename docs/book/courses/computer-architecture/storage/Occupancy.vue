<script setup>
import {ref} from 'vue'
import '../circuits/circuit.css'
const lengths=[[0,5],[1,3],[2,8],[5,7]]
const at=ref(2),side=ref(true)
const count=t=>lengths.filter(([a,b])=>a<=t&&t<b).length
const total=lengths.reduce((s,[a,b])=>s+b-a,0)
const highlight=(i,j)=>side.value?at.value===j:i===at.value
</script>
<template>
<figure class="ckt count">
  <div class="top">4 笔请求，观察 8 拍</div>
  <div class="small">点上方拍号逐拍计数，点左边字母看一项占了几拍。</div>
  <div class="grid">
    <small>拍</small>
    <button v-for="j in 8" :key="j" :aria-pressed="side&&at===j-1" @click="side=true;at=j-1">{{j-1}}</button>
    <template v-for="([a,b],i) in lengths" :key="i">
      <button :aria-pressed="!side&&at===i" @click="side=false;at=i">{{'ABCD'[i]}}</button>
      <span v-for="j in 8" :key="j" :class="{filled:a<j&&j<=b,focus:highlight(i,j-1)}"></span>
    </template>
    <small>占用</small><b v-for="j in 8" :key="j">{{count(j-1)}}</b>
  </div>
  <div class="answer" aria-live="polite">
    <template v-if="side">第 {{at}} 拍占用 {{count(at)}} 项。</template>
    <template v-else>{{'ABCD'[at]}} 占用 {{lengths[at][1]-lengths[at][0]}} 拍。</template>
    共 {{total}} 格，平均在途 {{total/8}} 项，每项平均占用 {{total/4}} 拍。
  </div>
</figure>
</template>
<style scoped>
.count .grid{margin-top:10px;grid-template-columns:2.1em repeat(8,1fr);align-items:center;gap:3px}
.count button{padding:0;min-height:30px}
.count span{border-radius:3px;height:29px;background:var(--vp-c-bg)}
.count .filled{background:var(--tint);border:1px solid var(--sel)}
.count .focus{outline:1px dashed var(--sel)}
.count .filled.focus{background:var(--sel)}
</style>
