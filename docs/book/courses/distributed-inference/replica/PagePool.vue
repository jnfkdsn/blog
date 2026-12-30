<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const n=ref(27), count=ref(2), shared=ref(true)
const per=computed(()=>Math.ceil(n.value/16))
const pages=computed(()=>count.value*per.value-(shared.value?count.value-1:0))
const extra=computed(()=>n.value%16===0?count.value:0)
</script>
<template>
  <figure class="di" data-demo="PagePool">
<label>每条请求 {{n}} 项<input type="range" min="16" max="49" step="1" v-model.number="n"></label>
<div class="choose"><button v-for="v in [27,32,33,48]" :key="v" @click="n=v" :aria-pressed="n===v">{{v}} 项</button></div>
<div class="choose">
 <button v-for="i in [2,4]" :key="i" :aria-pressed="count===i" @click="count=i">{{i}} 条</button>
 <button @click="shared=!shared" :aria-pressed="shared">共享首个整页</button>
</div>
<div v-if="shared" class="state active">共同持有一页，位置 0–15</div>
<div class="pair">
 <div v-for="r in count" :key="r">请求 {{r}} · 独占 {{per-Number(shared)}} 页
  <div class="bar" v-for="p in per-Number(shared)" :key="p"><i :style="{width:Math.min(16,n-16*(p-1+Number(shared)))*6.25+'%'}"></i></div>
 </div>
</div>
<div class="readout" aria-live="polite">共 {{pages}} 页，每侧 {{pages*1.75}} MiB。每条再写一项，要新分配 {{extra}} 页。</div>
<figcaption>假设首 16 项可共用、后续各自写入，按 Qwen3 两进程 FP32 历史估算。每条色带是一张独占页。</figcaption>
  </figure>
</template>
