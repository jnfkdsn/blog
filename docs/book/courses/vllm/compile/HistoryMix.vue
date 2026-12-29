<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0), j=ref(0)
const rows=[
 ['on',0,'0','0'],
 ['cross-on',149558,'0.265625','0.000048426'],
 ['cross-heads',150245,'0.203125','0.000011840'],
 ['heads',132562,'0.1953125','0.000004404']]
const r=computed(()=>rows[2*i.value+j.value])
</script>

<template>
<figure class="ve vc" data-demo="HistoryMix">
<div class="dim">位置 0–15 的 KV 来源</div><div class="controls"><button v-for="(s,k) in ['原始历史','融合历史']" :key="s" :aria-pressed="j===k" @click="j=k">{{s}}</button></div>
<div class="dim">消费位置 16 的程序</div><div class="controls"><button v-for="(s,k) in ['原始前向','融合前向']" :key="s" :aria-pressed="i===k" @click="i=k">{{s}}</button></div>
<div class="box" aria-live="polite">
 <strong>{{r[0]}}　输入 6602 → 首选 11</strong>
 <div class="stack"><span :style="{flex:r[1]}" class="accent"/><span :style="{flex:151936-r[1]}" class="history"/></div>
 改变 {{r[1]}} / 151936 项
 <div class="grid"><div class="lane">最大绝对差<span class="metric">{{r[2]}}</span></div><div class="lane">总变差距离<span class="metric">{{r[3]}}</span></div></div>
</div>
<figcaption>每种组合都与原始历史、原始前向相比。橙色统计不同的分数，绿色统计相同的分数。</figcaption>
</figure>
</template>
