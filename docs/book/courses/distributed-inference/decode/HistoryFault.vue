<script setup>
import "./decode.css"
import { ref, computed } from "vue"
import trace from "../../../../../examples/distributed-inference/decode/results/qwen.json"
const r=ref('B'), i=ref(1)
const now=computed(()=>trace.comparisons.find(v=>v.req===r.value&&v.step===(i.value?2:1)&&v.mode===(i.value===2?'repair':'swap')))
</script>
<template>
  <figure class="di" data-demo="HistoryFault">
<div class="choose"><button v-for="n in ['B','C']" :key="n" :aria-pressed="n===r" @click="r=n">请求 {{n}}</button></div>
<div class="choose"><button v-for="(s,j) in ['交换贡献','只恢复行序','回退并补算']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
<div class="legend">第 {{now.step}} 轮，用编号 {{now.token}}。与同轮正常路径比较。</div>
<div class="pair"><div :class="{bad:now.first}">首次残差差异<br><b>{{now.first||'无'}}</b> · {{now.peak.toFixed(4)}}</div><div :class="{bad:now.key}">本轮新 K / V<br><b>{{now.key.toFixed(4)}} / {{now.value.toFixed(4)}}</b></div></div>
<div class="flow"><span :class="{mark:i!==2}">第 14 层 · {{r}}:{{r==='B'?7:0}} 的历史{{i===2?'已重建':'有误'}}</span><b>→</b><span>首选 {{now.winner}}</span></div>
<div class="readout" aria-live="polite">正常首选 {{now.clean}}，TV {{now.tv.toFixed(5)}}。{{['下一层已经写入错误向量。','新键值相同，旧键值仍然参与注意力。','补算不产生第二份回复。'][i]}}</div>
<figcaption>取自 Qwen3 的两级 CPU 前向。残差和第 14 层本轮追加的键值均显示最大绝对分量差。首选相同不保证分布相同。</figcaption>
  </figure>
</template>
