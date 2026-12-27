<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[{"512":[26.752,27.264,45.412,50.816,37.76],"4096":[117.064,107.716,266.724,203.004,138.124],"16384":[580.464,577.424,1361.1799,842.916,550.944]},{"512":[26.368,26.368,44.892,49.256,37.352],"4096":[110.952,107.912,324.172,202.168,139.192],"16384":[580.888,579.308,1362.856,861.684,581.192]}]
const pick=ref(16384),run=ref(0)
const labels=["原 FP16","预先还原","逐次展开","直接移位","交错展开"]
const row=computed(()=>data[run.value][pick.value])
const max=computed(()=>Math.max(...row.value))
const best=computed(()=>row.value.indexOf(Math.min(...row.value)))
</script>
<template>
<figure class="ker pr-decodecost">
 <div class="panel">
  <div class="top">压缩历史与单步注意力的时间<span class="label">中位时间 · 微秒</span></div>
  <div class="options"><button v-for="k in Object.keys(data[0])" :key="k" @click="pick=+k" :aria-pressed="pick===+k">{{ k }} 位置</button></div>
  <div class="options"><button v-for="i in [0,1]" :key="i" @click="run=i" :aria-pressed="run===i">第 {{ i+1 }} 次采集</button></div>
  <div class="cost" v-for="(t,i) in row" :key="i"><span>{{ labels[i] }}</span><div class="strip"><i :style="{width:100*t/max+'%',background:i===best?'var(--ac)':'var(--hint)'}"/></div><b>{{ t.toFixed(2) }}</b></div>
  <div class="answer" aria-live="polite">交错展开比直接移位少用 {{(row[3]-row[4]).toFixed(2)}} 微秒，比原 FP16 {{row[4]>row[0]?"慢":"快"}} {{Math.abs(row[0]-row[4]).toFixed(2)}} 微秒。</div>
 </div>
 <figcaption>同一台设备上 16 个独立头，计入各段计算和最终合并。每档的最长横条按本次最大值缩放。</figcaption>
</figure>
</template>
<style scoped>
.cost{display:grid;grid-template-columns:5em minmax(0,1fr) 4.5em;gap:8px;align-items:center;margin:8px 0}.cost b{text-align:right}
</style>
