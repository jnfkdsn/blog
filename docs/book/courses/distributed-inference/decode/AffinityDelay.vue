<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const local = ref(3), remote = ref(1), policy = ref(1)
const labels = ['异地重算','等空位再取','提前取回']
const q0 = computed(()=>3*local.value)
const q1 = computed(()=>4*remote.value)
const fetchStart = computed(()=>policy.value===1?q1.value:0)
const compute = computed(()=>policy.value===0?q1.value:Math.max(q1.value, fetchStart.value+6))
const end = computed(()=>compute.value+(policy.value===0?16:4))
const gap = computed(()=>q0.value+4-end.value)
const pct = n=>100*n/32+'%'
</script>
<template>
  <figure class="di" data-demo="AffinityDelay">
    <label>副本 0 再等 {{local}} 轮 × 3 ms<input type="range" v-model.number="local" min="0" max="7" aria-label="命中侧剩余轮数"></label>
    <label>副本 1 再等 {{remote}} 轮 × 4 ms<input type="range" v-model.number="remote" min="0" max="4" aria-label="异地剩余轮数"></label>
    <div class="choose">
      <button v-for="(name,i) in labels" :key="name" :aria-pressed="policy===i" @click="policy=i">{{name}}</button>
    </div>
    <div class="legend"><b>副本 0 · 本地命中</b><span>{{q0}} ms 空出名额，{{q0+4}} ms 完成</span></div>
    <div class="track"><span class="idle" :style="{width:pct(q0)}"/><span :style="{width:pct(4)}">4</span></div>
    <div class="legend"><b>副本 1 · {{labels[policy]}}</b><span>{{q1}} ms 空出名额，{{end}} ms 完成</span></div>
    <div class="track"><span class="idle" :style="{width:pct(q1)}"/><span v-if="compute>q1" class="idle waiting" :style="{width:pct(compute-q1)}"/><span :style="{width:pct(end-compute)}">{{end-compute}}</span></div>
    <div v-if="policy" class="track"><span class="idle" :style="{width:pct(fetchStart)}"/><span class="other" :style="{width:pct(6)}">6</span></div>
    <div class="tally"><span>0</span><span>16</span><span>32 ms</span></div>
    <div class="readout" aria-live="polite">{{gap===0?'同时完成':'副本 '+(gap<0?0:1)+' 早 '+Math.abs(gap)+' ms 完成'}}。
      <span v-if="policy">副本 1 在 {{fetchStart+6}} ms 装好前缀，{{compute}} ms 开始计算后缀。</span>
    </div>
    <figcaption>各行从请求到达开始。实色为新请求计算，斜纹为空位等数据，独立的暖色行表示传输与安装。假设可在两项条件齐备时立即开批。</figcaption>
  </figure>
</template>
<style scoped>
.di .legend {display:flex;justify-content:space-between;flex-wrap:wrap;gap:0 10px}
.di .legend span {font-variant-numeric:tabular-nums}
.di .choose {display:grid;grid-template-columns:1fr 1.2fr 1fr}
.di .choose button {padding:6px 1px}
@container (max-width:320px) {.di .choose button {font-size:13px}}
.di .track span.idle {border:0}
.di .track span.waiting {background:repeating-linear-gradient(135deg,transparent 0 4px,var(--vp-c-text-3) 4px 6px)}
</style>
