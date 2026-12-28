<script setup>
import {computed,ref} from 'vue'
import data from '../../../../../examples/inference-optimization/results/capture/shapes.json'
import './panels.css'
const records=data.data.cases
const i=ref(3)
const modes=['False','None','True']
const row=computed(()=>records.None.records[i.value])
const reasons=[
 '三个试验各自从空缓存开始。此时 n = 4，b = 2。',
 'n 改成 6。自动策略重新跟踪变化的维度，True 的第一张图已能接收它。',
 'n 再变为 8。自动策略已放宽行数，执行图 2。',
 '回到 4 行。自动策略建立的第二张图也满足这次输入，实际执行了它。',
 'n 未变，b 降为 1。即使 True 的初版也要求 b 至少为 2。',
 '无人索要分数。b 为 0，取行的结果是一个空向量。',
 '回到 b = 2，n 变为 7。两种含符号行数的策略都找到了已有版本。'
]
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">把同一批输入交给三种形状策略</div>
  <div class="controls"><button v-for="(rec,j) in records.None.records" :key="j" :aria-pressed="j===i" @click="i=j">第 {{j+1}} 次</button></div>
  <div class="readout"><b>输入 {{row.n}} 行 → 取 {{row.b}} 行</b><span class="note">已知隐藏维 13</span></div>
  <div v-for="m in modes" :key="m">
   dynamic = {{m}}　<b class="accent">{{records[m].records[i].new.length?'新增':'复用'}}图 {{records[m].records[i].run[0]}}</b>
   <div class="stepbar"><span v-for="(r,j) of records[m].records" :key="j" :class="{yes:j===i}" :style="{opacity:j > i ? 0.42 : 1}">{{r.run[0]}}</span></div>
  </div>
  <div class="result" aria-live="polite">{{reasons[i]}}</div>
 </div>
 <figcaption>每个数字是一份后端对象的编号，各行独立计数。浅色格保留后续调用，便于比较同一次输入在哪一行触发了新版本。</figcaption>
</figure>
</template>
