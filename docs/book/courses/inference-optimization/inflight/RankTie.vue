<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import tree from '../../../../../examples/inference-optimization/results/inflight/tree.json'

const row=ref(2), mode=ref(2)
const draws=computed(()=>row.value===2?[.125,.55,.99]:[.448,.453125,.458])
const u=computed(()=>draws.value[mode.value])
const low=computed(()=>row.value===2?0:.445)
const high=computed(()=>row.value===2?1:.46)
function position(x) {
  return 100*(Math.max(low.value,Math.min(high.value,x))-low.value)/(high.value-low.value)
}
const results=computed(()=>[tree.data.law,tree.data.single].map(table=>{
 const r=table[row.value], rank=r.cuts.filter(v=>u.value>=v).length
 const ends=[0,...r.cuts,1]
 const bars=r.tokens.map((token,i)=>({token,width:position(ends[i+1])-position(ends[i]),hot:i===rank}))
 return {bars:bars.filter(b=>b.width>0),rank,token:r.tokens[rank],cut:r.cuts[0]}
}))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一个随机数怎样选出词元</div>
    <div class="controls">
      <button type="button" :aria-pressed="row===2" @click="row=2;mode=2">行 2 · 第三名更换</button>
      <button type="button" :aria-pressed="row===3" @click="row=3;mode=1">行 3 · 概率边界移动</button>
    </div>
    <div class="controls"><button type="button" v-for="(v,i) in draws" :key="v" :aria-pressed="mode===i" @click="mode=i">u = {{v}}</button></div>
    <div class="readout"><span>{{low}}</span><b>{{row===3?'放大第一条边界':'全部三个区间'}}</b><span>{{high}}</span></div>
    <div v-for="(r,i) in results" :key="i">
      <div class="readout"><b>{{i?'独立整句':'树验证'}} · {{r.token}}</b><span>首段至 {{r.cut.toFixed(6)}}</span></div>
      <div class="scale"><span v-for="bar in r.bars" :key="bar.token" :class="{hot:bar.hot}" :style="{width:bar.width+'%'}">{{bar.token}}</span>
      <i :style="{left:position(u)+'%'}"></i></div>
    </div>
    <div class="result" aria-live="polite">
      树验证第 {{results[0].rank+1}} 段 → {{results[0].token}}，整句第 {{results[1].rank+1}} 段 → {{results[1].token}}。{{results[0].token===results[1].token?'两边选中同一个词元。':row===2?'同一段质量分给了不同词元。':'第三名分数变化，竖线落在了两条边界之间。'}}
    </div>
  </div>
  <figcaption>竖线标出同一个随机数。行 2 展示本次设备返回的三个候选。行 3 只画出 0.445 到 0.460，第三段在图外。</figcaption>
</figure>
</template>

<style scoped>
.scale{display:flex;position:relative;margin:12px 0}
.scale span{box-sizing:border-box;font-size:12px;text-align:center;background:var(--box);padding:9px 0;border-right:1px solid var(--rule)}
.scale .hot{background:var(--sel);color:var(--tone);font-weight:bold}
.scale i{position:absolute;top:-6px;bottom:-6px;border-left:2px dashed var(--alert)}
</style>
