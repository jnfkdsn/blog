<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const a=ref(8)
const group=computed(()=>Math.floor(a.value/2)), rank=computed(()=>Math.floor(a.value/8))
</script>
<template>
  <figure class="di" data-demo="HeadGroup">
<label>查询头 {{a}}<input type="range" min="0" max="15" step="1" v-model.number="a"></label>
<div class="choose"><button v-for="v in [0,7,8,9,15]" :key="v" :aria-pressed="a===v" @click="a=v">Q{{v}}</button></div>
<div class="pair">
 <div v-for="r in [0,1]" :key="r" :class="{active:r===rank}">
  <b>秩 {{r}}</b>
  <div class="gqa" v-for="i in 4" :key="i" :class="{bold:4*r+i-1===group}">{{8*r+2*i-2}}、{{8*r+2*i-1}} → KV {{4*r+i-1}}</div>
 </div>
</div>
<div class="readout" aria-live="polite">Q{{a}} 读秩 {{rank}} 上的 KV {{group}}，即本地第 {{group%4}} 号头。输出接到 O 的第 {{128*a}}…{{128*a+127}} 行。</div>
<figcaption>每一行的两个查询头共用键和值，各有自己的注意力分数。行号按数学权重从 0 起算。</figcaption>
  </figure>
</template>
<style scoped>
.gqa{padding:4px 6px;color:var(--vp-c-text-2)}.bold{color:var(--accent);font-weight:700;background:var(--vp-c-bg);border-radius:6px}
</style>
