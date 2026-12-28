<script setup>
import {ref,computed} from 'vue'
import split from '../../../../../examples/inference-optimization/results/split.json'
import './diagrams.css'
const u=ref(0.55)
const samples=computed(()=>['transformers0','direct14'].map((k,i)=>{
 const dist=split.distributions[k],p=dist.p
 const j=u.value<p[0]?0:u.value<p[0]+p[1]?1:2
 return {label:i?'分页 · 14+3':'Transformers · 整段',word:['PAR','Paris','paris'][j],index:dist.ids[j],p}
}))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">相同随机数会选到同一个词元吗</div>
  <div class="controls"><button @click="u=0.55" :aria-pressed="u===0.55">改用 0.55</button><button @click="u=0.9248652458190918" :aria-pressed="u===0.9248652458190918">实际抽取值</button></div>
  <label>随机数 {{u.toFixed(6)}}<input type="range" v-model.number="u" min="0" max="0.999999" step="0.000001"></label>
  <div v-for="r in samples">
   <div class="readout">{{r.label}}<b>{{r.word}} · {{r.index}}</b></div>
   <div class="cdf"><span v-for="p in r.p" :style="{width:100*p+'%'}"></span><i :style="{left:u*100+'%'}"></i></div>
   <div class="note">分界 {{r.p[0].toFixed(4)}}、{{(r.p[0]+r.p[1]).toFixed(4)}}</div>
  </div>
  <div class="result" aria-live="polite">{{samples[0].index===samples[1].index?'选到相同编号。两条分界线仍有差异。':'选到不同编号。此刻两条路径的最高分编号依然相同。'}}</div>
 </div>
 <figcaption>从左到右分别为 PAR、Paris、paris，均带前导空格。竖线为同一个随机数。分界按随包浮点概率求和，交互用实数区间说明采样，不模拟边界上的 FP32 舍入。</figcaption>
</figure>
</template>
<style scoped>
.cdf {display:flex;height:22px;position:relative;margin-top:12px}
.cdf span{background:var(--tone)}
.cdf span:nth-child(2){background:var(--vp-c-warning-1)}
.cdf span:nth-child(3){background:var(--vp-c-text-3)}
.cdf i{position:absolute;top:-6px;bottom:-6px;width:3px;transform:translateX(-1px);background:var(--vp-c-text-1);box-shadow:0 0 0 1px var(--vp-c-bg)}
</style>
