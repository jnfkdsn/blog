<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const split=ref(false)
const lens=computed(()=>split.value?[528,528,528,528,528,433,33,33,33,33,33]:[3073,33,33,33,33,33])
</script>
<template>
<figure class="ker cs-tailwork">
 <div class="panel">
  <div class="top">六条请求的工作分配<span class="label">每行代表一个键值头的一项工作</span></div>
  <div class="options"><button v-for="(s,i) in ['默认','长历史分六段']" :aria-pressed="split===!!i" @click="split=!!i">{{s}}</button></div>
<div class="tasks" v-for="(v,i) in lens" :key="i"><small>{{v>33?'长 '+(i+1):'短 '+(i-lens.length+6)}}</small><div class="strip"><i :style="{width:100*v/3073+'%',background:v>33?'var(--ac)':'var(--amber)'}"/></div><b>{{v}}</b></div>
  <div class="answer" aria-live="polite">主网格为 {{lens.length}} × 8 块。每头仍看 3238 个位置，{{split?'最长任务从 3073 个位置减到 528 个。':'其中 3073 个位置集中在同一个任务中。'}}</div>
 </div>
 <figcaption>横条表示逻辑长度，未按块补齐，也没有计入分段后的合并。这里没有假设各块实际开始的时间。</figcaption>
</figure>
</template>
<style scoped>
.tasks{display:grid;grid-template-columns:3em 1fr 3em;align-items:center;gap:6px}.tasks b{text-align:right}.strip i{min-width:2px}
</style>
