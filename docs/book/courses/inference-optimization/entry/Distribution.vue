<script setup>
import {ref,computed} from 'vue'
import split from '../../../../../examples/inference-optimization/results/split.json'
import run from '../../../../../examples/inference-optimization/results/model.json'
import './diagrams.css'
const selected=ref(0.55)
const u=computed(()=>Math.fround(selected.value))
const actual=run.schedule.turns[0].draws[1]
const probes=run.controls.boundary_B
const samples=computed(()=>['transformers0','direct14'].map((k,i)=>{
 const dist=split.distributions[k], [a,b]=dist.cuts
 const j=Number(u.value>=a)+Number(u.value>=b)
 return {label:i?'分页 · 14+3':'Transformers · 整段',word:['PAR','Paris','paris'][j],index:dist.ids[j],p:[a,b-a,1-b],a,b}
}))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">相同随机数会选到同一个词元吗</div>
  <div class="controls"><button type="button" @click="selected=0.55" :aria-pressed="selected===0.55">改用 0.55</button><button type="button" @click="selected=actual" :aria-pressed="u===actual">实际抽取值</button></div>
  <div class="note">分页路径第二条分界的相邻 FP32 数</div>
  <div class="controls"><button type="button" v-for="([value],i) in probes" :key="i" :aria-pressed="u===value" @click="selected=value">{{['前一个数','恰在分界','后一个数'][i]}}</button></div>
  <label>实际比较的数 {{u}}<input type="range" v-model.number="selected" min="0" max="0.999999" step="0.000001"></label>
  <div v-for="r in samples" :key="r.label">
   <div class="readout">{{r.label}}<b>{{r.word}} · {{r.index}}</b></div>
   <div class="cdf"><span v-for="(p,i) in r.p" :key="i" :style="{width:100*p+'%'}"></span><i :style="{left:u*100+'%'}"></i></div>
   <div class="note">第一条分界 {{r.a.toFixed(6)}}<br>第二条分界 {{r.b}}</div>
  </div>
  <div class="result" aria-live="polite">{{samples[0].index===samples[1].index?'选到相同编号。两条分界线仍有差异。':'选到不同编号。此刻两条路径的最高分编号依然相同。'}}</div>
 </div>
 <figcaption>从左到右分别为 PAR、Paris、paris，均带前导空格。竖线为同一个随机数。分界取自设备记录，随机数按 FP32 比较。相邻数在图上相距不足一个像素，可以对照编号。</figcaption>
</figure>
</template>
<style scoped>
.cdf {display:flex;height:22px;position:relative;margin-top:12px}
.cdf span{background:var(--tone)}
.cdf span:nth-child(2){background:var(--vp-c-warning-1)}
.cdf span:nth-child(3){background:var(--vp-c-text-3)}
.cdf i{position:absolute;top:-6px;bottom:-6px;width:3px;transform:translateX(-1px);background:var(--vp-c-text-1);box-shadow:0 0 0 1px var(--vp-c-bg)}
</style>
