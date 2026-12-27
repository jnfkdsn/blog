<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[{"1":[122.112,121.472,100.46,20.332],"8":[53.556,52.468,84.568,21.02],"16":[54.124,53.62,89.092,29],"32":[74.888,74.464,115.828,45.816],"64":[81.896,81.956,117.792,75.344],"128":[156.604,156.76,206.82,163.292],"256":[316.516,316.536,372.368,335.532],"512":[668.784,667.488,742.868,716.572]},{"1":[122.112,121.344,102.016,20.352],"8":[50.392,50.568,83.496,20.756],"16":[56.972,55.248,94.124,30.392],"32":[73.888,72.832,114.604,44.9],"64":[79.088,80.192,110.688,70.476],"128":[156.56,156.592,208.152,163.684],"256":[255.4,256.404,310.336,270.224],"512":[674.456,674.468,749.972,717.632]}]
const pick=ref(64),run=ref(0)
const labels=["原 FP16","预先还原","逐次展开","Marlin"]
const row=computed(()=>data[run.value][pick.value])
const max=computed(()=>Math.max(...row.value))
const best=computed(()=>row.value.indexOf(Math.min(...row.value)))
</script>
<template>
<figure class="ker pr-crossing">
 <div class="panel">
  <div class="top">投影行数与内核时间<span class="label">中位时间 · 微秒</span></div>
  <div class="options"><button v-for="k in Object.keys(data[0])" :key="k" @click="pick=+k" :aria-pressed="pick===+k">{{ k }} 行</button></div>
  <div class="options"><button v-for="i in [0,1]" :key="i" @click="run=i" :aria-pressed="run===i">第 {{ i+1 }} 次采集</button></div>
  <div class="cost" v-for="(t,i) in row" :key="i"><span>{{ labels[i] }}</span><div class="strip"><i :style="{width:100*t/max+'%',background:i===best?'var(--ac)':'var(--hint)'}"/></div><b>{{ t.toFixed(2) }}</b></div>
  <div class="answer" aria-live="polite">{{pick}} 行时，Marlin 比原 FP16 {{row[3]<row[0]?"快":"慢"}} {{Math.abs(row[0]-row[3]).toFixed(2)}} 微秒。</div>
 </div>
 <figcaption>每一档形状共用同一横轴，最长条对应当前最大值。切到 128 行，再对照两次采集。</figcaption>
</figure>
</template>
<style scoped>
.cost{display:grid;grid-template-columns:5em minmax(0,1fr) 4.5em;gap:8px;align-items:center;margin:8px 0}.cost b{text-align:right}
</style>
