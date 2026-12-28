<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import rows from '../../../../../examples/inference-optimization/results/inflight/rows.json'
const mode=ref(1)
const t=computed(()=>rows.data.rows[mode.value])
const label=i=>t.value.order[t.value.layout[0].filter(q=>q<=i).length-1]
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">真实记录中的三种行表</div><div class="controls"><button type="button" v-for="(label,i) in ['CA','A_C','C_A']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div class="line"><span>行</span><span>请求</span><span>位置</span><span>页 · 偏移</span><span>输出</span></div>
    <div class="line" v-for="(p,i) in t.positions" :key="i" :class="{accent:t.take.includes(i),note:label(i)==='_'}"><b>{{i}}</b><span>{{label(i)==='_'?'临时':label(i)}}</span><span>{{p}}</span><span>{{t.writes[0][i]}} · {{t.writes[1][i]}}</span><b>{{t.take.includes(i)?t.take.indexOf(i):'—'}}</b></div>
    <div class="result" aria-live="polite">输出顺序 C、A，取行 [{{ t.take.join(', ') }}]<br>扁平页表 [{{t.layout[2].join(', ')}}]</div>
  </div>
  <figcaption>每种编排都从同一个起点独立运行。按分配顺序取得新页，所以相同请求在不同实验中可能占用不同物理页。</figcaption>
</figure>
</template>

<style scoped>
.line{display:grid;grid-template-columns:.6fr 1fr 1fr 1.5fr 1fr;text-align:center;padding:6px 0;margin:0;border-bottom:1px solid var(--rule)}
</style>
