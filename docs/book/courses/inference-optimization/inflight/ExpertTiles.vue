<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import router from '../../../../../examples/inference-optimization/results/inflight/router.json'
const mode=ref(0)
const d=computed(()=>router.cases[['same','different','reverse'][mode.value]])
const count=i=>d.value.order.slice(i*16,i*16+16).filter(j=>j<32).length
const job=computed(()=>d.value.order.indexOf(0))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">32 个固定的程序实例，哪些会读专家权重？</div><div class="controls"><button type="button" v-for="(label,i) in ['同一行重复','八行不同','八行倒序']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div class="tiles">
     <div v-for="(_,i) in 32" :key="i" :class="{active:i<d.blocks.length}">
     <b>{{i<d.blocks.length?'E'+d.blocks[i]:'—'}}</b>
     <div v-if="i<d.blocks.length">{{count(i)}} 行</div><div v-else>返回</div>
     <div class="lane"><i :style="{width:count(i)*100/16+'%'}"></i></div></div>
    </div>
    <div class="result" aria-live="polite">{{d.blocks.length}} 块计算 · 对齐 {{d.extent}} 行 · 有效 32 行<br>任务 0 → 专家 {{d.ids[0][0]}}，在排列下标 {{job}}</div>
  </div>
  <figcaption>每个方格代表一个 16 行的块。E 后是专家号，条长只算真实任务。倒序后注意看任务 0 的去向。</figcaption>
</figure>
</template>

<style scoped>
.tiles{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:4px;text-align:center;font-size:12px}.tiles>div{background:var(--box);border-radius:5px;padding:4px 2px;color:var(--quiet)}.tiles .active{background:var(--sel);color:var(--tone)}.tiles .lane{height:4px}@media(max-width:525px){.tiles{grid-template-columns:repeat(4,minmax(0,1fr))}}
</style>
