<script setup>
import "./context.css"
import { ref, computed } from "vue"
const mode=ref(0)
const rows=computed(()=>Array.from({length:16},(_,j)=>{const a=j%(mode.value===2?4:2),b=j%(mode.value===0?4:2);return [a,b]}))
</script>

<template>
  <figure class="di cp" data-demo="Resize">
    <div class="choose"><button v-for="(s,i) in ['扩至四路','只分新增','缩至两路']" :key="s" :aria-pressed="i===mode" @click="mode=i">{{s}}</button></div>
    <div class="legend">位置 0–15 · 上方为位置，下方为原秩 → 新秩</div>
    <div class="matrix" style="grid-template-columns:repeat(4,1fr)">
    <span v-for="([a,b],t) in rows" :key="t" :class="a===b?'blue':'orange'">{{t}}<b>{{a}} → {{b}}</b></span>
    </div>
    <div class="readout" aria-live="polite">{{['8 项跨秩。位置 8 留在原秩，本地序号也会变化。','旧历史不动。位置 16 起改用四路，需要同时解释两段映射。','进程 2、3 要交出 8 项原来的唯一副本。'][mode]}}</div>
    <figcaption>旧前缀共 16 项，每次一个位置。没有计入本地重排、格式和分配。</figcaption>
  </figure>
</template>
