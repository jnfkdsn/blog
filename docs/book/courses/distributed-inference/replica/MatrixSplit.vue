<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const mode=ref(1)
const views=[
 [['第 0 列','2 − 4 − 3 = −5'],['第 1 列','4 − 1 + 9 = 12'],'依列号放回　(−5, 12)'],
 [['第 0、1 行','2(1, 2) − (4, 1) = (−2, 3)'],['第 2 行','3(−1, 3) = (−3, 9)'],'同列相加　(−2 − 3, 3 + 9) = (−5, 12)'],
 [['全部','(−5, 12)'],['全部','(−5, 12)'],'任取一份　(−5, 12)']
]
const state=computed(()=>views[mode.value])
</script>
<template>
  <figure class="di" data-demo="MatrixSplit">
<div class="choose"><button v-for="(t,i) in ['按列切','按行切','完整复制']" :key="t" :aria-pressed="mode===i" @click="mode=i">{{t}}</button></div>
<div class="grid" aria-label="每个权重项由谁读取">
  <template v-for="(row,i) in [[1,2],[4,1],[-1,3]]" :key="i">
    <b>x{{i}} = {{[2,-1,3][i]}}</b>
    <span v-for="(v,j) in row" :key="j" :class="mode===2?'':(mode===0?j:i===2)?'second':'first'">{{v}} <small>{{mode===2?'两侧':'秩 '+(mode===0?j:Number(i===2))}}</small></span>
  </template>
</div>
<div class="pair"><div v-for="r in [0,1]" :key="r"><b>秩 {{r}} · {{state[r][0]}}</b><br>{{state[r][1]}}</div></div>
<div class="readout" aria-live="polite">{{state[2]}}</div>
<figcaption>中间两列表示权重矩阵。切法改变了每人需要的输入和输出的含义，完整结果不变。</figcaption>
  </figure>
</template>
<style scoped>
.grid {display:grid;grid-template-columns:repeat(3,1fr);text-align:center;gap:4px;align-items:center}
.grid span{border-radius:6px;padding:6px 2px;background:var(--vp-c-bg)}
.grid .first{background:var(--tint);color:var(--accent)}.grid .second{background:var(--vp-c-warning-soft);color:var(--warm)}
small {display:block}
</style>
