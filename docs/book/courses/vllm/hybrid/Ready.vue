<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const choice=ref(0)
const options=[
  {label:'旧尾页可用', kv:1, full:true, gdn:true},
  {label:'没有旧尾页', kv:3, full:false, gdn:true},
  {label:'递推块刚登记', kv:1, full:true, gdn:false}
]
const row=computed(()=>options[choice.value])
const ready=computed(()=>row.value.full && row.value.gdn)
</script>

<template>
<figure class="ve hy" data-demo="Ready">
<div class="controls"><button v-for="(r,i) in options" :key="i" :aria-pressed="choice===i" @click="choice=i">{{r.label}}</button></div>
<div aria-live="polite">
  <div class="hy-row"><strong>共同命中 6 项</strong><span>块长 8 · 匹配单位 2</span></div>
  <div class="hy-grid">
    <b :class="row.full?'hy-ok':'hy-lost'">全注意力 · 块 {{row.kv}}<br/>{{row.full?'已有 6 行':'本轮要写 8 行'}}</b>
    <b :class="row.gdn?'hy-ok':'hy-lost'">递推 · 块 2<br/>{{row.gdn?'已有快照':'本轮要写快照'}}</b>
  </div>
  <div class="hy-note" :class="ready?'ok':'warn'">
    <strong>{{ready?'本轮分配成功':'本轮推迟分配'}}</strong><br/>
    {{ready?'用块 1 代替尚未写好的 3。':row.full?'已换成块 1，仍须等块 2 写好。':'只能用块 3，复制要等它写好。'}}
  </div>
  <div class="hy-row"><span>{{ready?'本轮':'下一轮'}}的复制安排</span><strong>{{row.kv}} → 4　2 → 6</strong></div>
</div>
<figcaption>三次独立的 CPU 管理器实验。颜色表示能否作为本轮的复制源。箭头表示管理器安排的复制任务，实验只保留块表和任务。</figcaption>
</figure>
</template>
