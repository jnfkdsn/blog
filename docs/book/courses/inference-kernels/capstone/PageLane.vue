<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const row=ref(1),wrong=ref(false)
const pick=computed(()=>wrong.value?3+row.value:8*row.value+3)
</script>
<template>
<figure class="ker cs-pagelane">
 <div class="panel">
  <div class="top">从 NHD 页抽取头 3<span class="label">每个小格 256 字节</span></div>
  <div class="options"><button v-for="(s,i) in ['行距 2048','误按连续复制']" :aria-pressed="wrong===!!i" @click="wrong=!!i">{{s}}</button></div>
<div class="line">输出行 {{row}}<input type="range" min="0" max="15" v-model.number="row" aria-label="输出行号"></div>
<div class="page"><i v-for="i in 128" :class="{wanted:(i-1)%8===3,pick:i-1===pick}"/></div>
<div class="metrics"><span>源字节偏移<b>{{pick*256}}</b></span><span>目的字节偏移<b>{{row*256}}</b></span></div>
  <div class="answer" aria-live="polite">这次读到位置 {{Math.floor(pick/8)}} 的头 {{pick%8}}。{{pick===row*8+3?'和目标行一致。':'预期位置 '+row+' 的头 3。'}}</div>
 </div>
 <figcaption>行是页内位置，列是键值头。带框一列为目标，实心格为实际选中的片段。两个方案都从同一个地址开始。</figcaption>
</figure>
</template>
<style scoped>
.page{display:grid;grid-template-columns:repeat(8,1fr);gap:2px}.page i{height:9px;background:var(--vp-c-bg-soft)}.page .wanted{background:var(--tile);border:1px solid var(--ac)}.page .pick{background:var(--amber)}
</style>
