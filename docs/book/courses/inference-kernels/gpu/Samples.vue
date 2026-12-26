<script setup>
import {ref,computed} from 'vue'
import runA from '../../../../../examples/inference-kernels/results/timings.json'
import runB from '../../../../../examples/inference-kernels/results/repeat.json'
import './panels.css'
const proc=ref(0), tag=ref('8'), mode=ref('shift'), round=ref(0)
const source=computed(()=>[runA,runB][proc.value])
const sample=computed(()=>tag.value==='s'?source.value.single:source.value.rows[tag.value])
const series=computed(()=>sample.value.samples.w1.map(([a,b],i)=>[a,mode.value==='wall'?b:sample.value.samples[mode.value][i][0]]))
const q=computed(()=>Math.max(...series.value.flat()))
const count=computed(()=>series.value.filter(([x,y])=>y>x).length)
const desc={shift:'错开 4 B',w4:'四束',wall:'同步墙钟'}
const median=col=>{const a=series.value.map(p=>p[col]).sort((a,b)=>a-b);return ((a[7]+a[8])/2).toFixed(3)}
</script>
<template>
<figure class="ker samples">
 <div class="panel">
  <div class="top">16 轮配对计时<span class="label">每次启动摊到的微秒数</span></div>
  <div class="options">
   <button v-for="i in [0,1]" :key="i" :aria-pressed="proc===i" @click="proc=i">进程 {{i+1}}</button>
   <select aria-label="行数和重复次数" v-model="tag">
    <option value="s">8 行 · 单次</option>
    <option v-for="n in ['8','4096','65536','98304','131072']" :key="n" :value="n">{{n}} 行 · 连续 {{source.rows[n].repeat}} 次</option>
   </select>
  </div>
  <div class="options"><span class="label">与一束对齐比较</span><button v-for="(s,k) in desc" :key="k" :aria-pressed="mode===k" @click="mode=k">{{s}}</button></div>
  <div class="line label"><span>上界 {{q.toFixed(2)}} μs</span><span>重复 {{sample.repeat}} 次取平均</span></div>
  <div class="bars">
   <button v-for="([a,b],i) in series" :key="i" :aria-label="'第 '+(i+1)+' 轮'" :aria-pressed="round===i" @click="round=i"><i :style="{height:100*a/q+'%'}"/><i :style="{height:100*b/q+'%'}"/></button>
  </div>
  <div class="line label"><span>第 1 轮</span><span>第 16 轮</span></div>
  <div class="line"><span><b>▍</b>一束中位数 {{median(0)}}</span><span><em>▍</em>{{desc[mode]}}中位数 {{median(1)}}</span></div>
  <div class="answer" aria-live="polite">第 {{round+1}} 轮，一束对齐为 {{series[round][0].toFixed(3)}} μs，{{desc[mode]}}为 {{series[round][1].toFixed(3)}} μs。16 轮里后者有 {{count}} 轮更长。</div>
 </div>
 <figcaption>选中每组柱子查看这轮的读数。各组共用左上方标出的纵轴上界，切换数据时按该组最大值重设。前两种比较用事件时间，墙钟与基准取自同一次测量。</figcaption>
</figure>
</template>
<style scoped>
.bars{display:grid;grid-template-columns:repeat(16,minmax(0,1fr));height:125px;border-block:1px solid var(--edge)}
.bars button{display:flex;justify-content:center;align-items:flex-end;gap:1px;height:100%;padding-inline:9%;background:transparent;min-width:0}
.bars button[aria-pressed=true]{background:var(--tile);outline:1px solid var(--ac)}
.bars i{background:var(--ac);width:38%;min-height:1px;border-radius:2px 2px 0 0}
.bars i+i{background:var(--amber)}
.line b{color:var(--ac)}.line em{color:var(--amber);font-style:normal}
</style>
