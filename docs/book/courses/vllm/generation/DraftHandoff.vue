<script setup>
import './generation.css'
import {ref, computed} from 'vue'
const swap = ref(false)
const cases = [
  {name:'A', slot:2, token:504, p:0.0000398880965, q:[0.00086111223,0.00038684667], y:[7468,2038]},
  {name:'B', slot:1, token:432, p:0.01067776026, q:[0.16613041906,0.03661542377], y:[1393,44463]},
]
const at = computed(()=>Number(swap.value))
</script>

<template>
<figure class="ve vc gen" data-demo="DraftHandoff">
<div class="trace"><b>起草顺序</b><div class="slot">B · 槽 1</div><div class="slot">A · 槽 2</div></div>
<div class="trace"><b>验证顺序</b><div class="slot">A · 槽 2</div><div class="slot">B · 槽 1</div></div>
<div class="controls">
<button :aria-pressed="!swap" @click="swap=false">按请求槽取分数</button>
<button :aria-pressed="swap" @click="swap=true">错用上一批行序</button>
</div>
<div class="flow" aria-live="polite">
  <div v-for="(item,i) in cases" :key="item.name" class="lane" :class="swap?'warn':'safe'">
    <strong>请求 {{item.name}} · 提议 {{item.token}}</strong>
    <div>读取 {{cases[swap ? 1-i : i].name}} 的 q，接受概率 {{(100*item.p/item.q[at]).toFixed(2)}}%</div>
    <div>拒绝 → 重采样得到 <b :class="swap?'stop':'pass'">{{item.y[at]}}</b></div>
  </div>
</div>
<figcaption>第二批的两个内核对照。候选、目标分数、位置和随机种子保持不动。按钮切换的是实际复算记录，百分比由词表分数推得。</figcaption>
</figure>
</template>
