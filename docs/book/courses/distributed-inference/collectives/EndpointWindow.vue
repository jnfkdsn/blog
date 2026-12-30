<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const idx=ref(0)
const win=computed(()=>idx.value?{w:150,ep:[[0,18],[121,1724]],mm:[[22,38],[43,52],[58,71],[76,94],[95,111]]}:{w:4652,ep:[[0,4652]],mm:[[2212,4160],[4328,4429]]})
</script>
<template>
  <figure class="di" data-demo="EndpointWindow">
<div class="choose"><button v-for="(k,i) in ['预填充','解码']" :key="i" :aria-pressed="idx===i" @click="idx=i">{{k}}</button></div>
<div class="state"><b>观察窗口　0–{{win.w}} μs</b>
<div v-for="(row,i) in [win.ep,win.mm]" :key="i" class="lane">{{i?'GEMM · 流 7':idx?'端点 · 流 7':'端点 · 流 16'}}
<div class="rail"><i v-for="([a,b],j) in row" :key="j" :class="{alt:i===1}" :style="{left:a*100/win.w+'%',width:(Math.min(b,win.w)-a)*100/win.w+'%'}"></i></div>
</div></div>
<div class="readout" aria-live="polite">窗口内交集 {{idx?0:2049}} μs。{{idx?'第二段端点内核持续至 1724 μs，图中只画开头。':'两段矩阵乘都在端点内核期间执行。'}}</div>
<figcaption>时间原点取各文件最早一段被选中的端点内核。两图时间尺度不同。轨道按类别分行，同流工作仍按实际时间排列。</figcaption>
  </figure>
</template>
<style scoped>
.lane{margin-top:10px}
</style>
