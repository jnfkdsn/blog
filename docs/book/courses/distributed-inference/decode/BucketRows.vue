<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const n=ref(8)
const task=ref(0)
const names=['A','B','C₀','C₁','C₂']
const sets=[[0,1,2,3,4],[0,1,4],[2,3,4]]
const count=computed(()=>sets[task.value].filter(j=>j<n.value/2).length)
</script>
<template>
  <figure class="di" data-demo="BucketRows">
<div class="choose"><button v-for="k in [6,8]" :key="k" :aria-pressed="n===k" @click="n=k">{{k}} 行规格</button></div>
<div class="choose"><button v-for="(s,i) in ['追加 KV','末行预测','C 的均值']" :key="s" :aria-pressed="task===i" @click="task=i">{{s}}</button></div>
<div class="tally"><strong>秩 0</strong><strong>秩 1</strong></div>
<div class="ticks" style="position:relative" :style="{gridTemplateColumns:'repeat('+n+',1fr)'}">
  <i style="position:absolute;left:50%;top:-4px;bottom:-4px;border-left:1px solid var(--vp-c-text-1)"/>
  <span v-for="i in n" :key="i" :class="{active:sets[task].includes(i-1),bad:i>5}">{{names[i-1]||'补'}}</span>
</div>
<div class="readout" aria-live="polite">收集前，所选行在两片中分别占 {{count}} 行和 {{sets[task].length-count}} 行。<br><strong>{{['按头切分后，两侧各写 5 个位置。','按词表切分后，两侧各投影 3 行。','分片池化只需交换局部和与计数。'][task]}}</strong></div>
<figcaption>底色标出相关的残差行。填充 {{n-5}} 行，有效输入占 {{(500/n).toFixed(1)}}%。改变规格，观察 C 的三行如何分配。</figcaption>
  </figure>
</template>
