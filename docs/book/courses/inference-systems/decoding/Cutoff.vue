<script setup>
import {computed,ref} from 'vue'
import '../recovery/trace.css'
import trace from '../../../../../examples/inference-systems/results/inflight/device.json'
const alpha=ref(8960)
const upper=9010,lower=8890
const threshold=computed(()=>alpha.value/10000)
const offset = x => ((x*10000-lower)/(upper-lower)*100)+'%'
// Chapter 30 measures the raw probability of 3837 on both paths.
// Both have the same two highest logits. The displayed range never needs a third.
const p2=1/(1+Math.exp(24.125-21.375))
const rows=computed(()=>trace.batch.split.logp.slice(0,2).map((lp,i)=>{
  const mass=Math.exp(lp)
  return {mass,name:i?'八条混批':'单条执行',other:mass>=threshold.value?0:p2}
}))
const distance=computed(()=>Math.abs(rows.value[0].other-rows.value[1].other))
</script>
<template>
<figure class="restore-fig">
  <strong>同一条提示，两处不同的截断边界</strong>
  <div class="opts">
    <button v-for="x in [8900,8960,9000]" :key="x" :aria-pressed="alpha===x" @click="alpha=x">{{(x/10000).toFixed(3)}}</button>
  </div>
  <label>Top-p 阈值　{{threshold.toFixed(4)}}
    <input type="range" :min="lower" :max="upper" v-model.number="alpha" step="1">
  </label>
  <div class="axis"><span>0.889</span><span>0.901</span></div>
  <div aria-live="polite">
    <div class="sample" v-for="r in rows" :key="r.name">
      {{r.name}} · 首项 {{r.mass.toFixed(6)}}
      <div class="rail"><span :style="{width:offset(r.mass)}"></span><i :style="{left:offset(threshold)}"></i></div>
      <div class="cells"><span class="teal">3837<br>{{((1-r.other)*100).toFixed(2)}}%</span><span :class="r.other?'blue':'gold'">11<br>{{r.other?(r.other*100).toFixed(2)+'%':'未入选'}}</span></div>
    </div>
    <div class="note">截断后 TV 为 {{distance.toFixed(5)}}。{{distance?'只有混批需要保留第二名。':rows[0].other?'两边都保留两项，概率比相同。':'两边都只保留第一名。'}}</div>
  </div>
  <figcaption>横轴放大 0.889 到 0.901 这一段。实色终点是截断前第一名的概率，竖线是所选阈值。下方显示重新归一化后的概率。</figcaption>
</figure>
</template>
<style scoped>
.axis {display:flex;justify-content:space-between;color:var(--vp-c-text-2);font-size:.8rem}
.rail {display:flex;position:relative;height:14px;margin:.55rem 0 .7rem;border-radius:3px;background:var(--vp-c-divider)}
.rail span {background:var(--sea);border-radius:3px}
.rail i {position:absolute;border-left:2px solid var(--vp-c-text-1);top:-5px;bottom:-5px}
.sample {margin-top:.75rem}
input {display:block;margin-top:.45rem}
</style>
