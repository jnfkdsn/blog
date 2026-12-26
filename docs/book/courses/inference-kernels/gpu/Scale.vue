<script setup>
import {computed,ref} from 'vue'
import first from '../../../../../examples/inference-kernels/results/timings.json'
import again from '../../../../../examples/inference-kernels/results/repeat.json'
import './panels.css'
const proc=ref(0),rows=ref(98304),visible=ref(false)
const rec=computed(()=>[first,again][proc.value])
function med(v){const a=v.map(x=>x[0]).sort((a,b)=>a-b);return (a[7]+a[8])/2}
const measured=n=>med(rec.value.rows[n].samples.w1)
const pred=computed(()=>measured(65536)*rows.value/65536)
const copy=computed(()=>med(rec.value.cal.samples.copy)*1032*rows.value/rec.value.cal.copy_bytes)
const series=computed(()=>[copy.value,pred.value,...(visible.value?[measured(rows.value)]:[])])
const names=['按复制带宽','按归约外推','实测中位数']
const difference=computed(()=>100*(pred.value/measured(rows.value)-1))
</script>
<template>
<figure class="ker scale">
 <div class="panel">
  <div class="top">只用 65536 行外推 <span class="label">校准用时 {{measured(65536).toFixed(3)}} μs</span></div>
  <div class="options"><button v-for="i in [0,1]" :key="i" :aria-pressed="proc===i" @click="proc=i">进程 {{i+1}}</button></div>
  <div class="options"><button v-for="n in [8,4096,98304,131072]" :key="n" :aria-pressed="n===rows" @click="rows=n;visible=false">{{n}} 行</button></div>
  <div v-for="(v,i) in series" :key="i">
   <div class="line">{{names[i]}}<b class="num">{{v.toFixed(v<1?4:3)}} μs</b></div>
   <div class="strip"><i :style="{width:100*v/Math.max(...series)+'%',background:i===2?'var(--amber)':i===1?'var(--ac)':'var(--hint)'}"/></div>
  </div>
  <div class="options"><button @click="visible=!visible" :aria-pressed="visible">{{visible?'收起实测':'展开实测'}}</button></div>
  <div v-if="visible" class="answer" aria-live="polite">按行数外推比实测{{difference>0?'高':'低'}} {{Math.abs(difference).toFixed(2)}}%。本组每次连续提交 {{rec.rows[rows].repeat}} 个内核。 </div>
 </div>
 <figcaption>各条从零起，最长条随当前可见数据缩放。复制程序的读写比例、归约的线程分工都维持原样。两种估计都没有加上固定开销。</figcaption>
</figure>
</template>
