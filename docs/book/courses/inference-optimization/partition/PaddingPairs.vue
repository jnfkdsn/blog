<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
import first from '../../../../../examples/inference-optimization/results/partition/padding.json'
import repeat from '../../../../../examples/inference-optimization/results/partition/repeat.json'
const i=ref(5),mode=ref(1),source=ref(0)
const lengths=[129,257,513,1025,2049,2177,3073,3585]
const snap=computed(()=>[first,repeat][source.value].data.samples.find(x=>x.length===lengths[i.value]))
const points=computed(()=>snap.value.timings_us[['eager','replay','append'][mode.value]].map(([a,b])=>b-a))
const extent=computed(()=>Math.max(.2,...points.value.map(Math.abs)))
function q(p){
 const a=[...points.value].sort((x,y)=>x-y),j=(a.length-1)*p,k=Math.floor(j)
 return (a[k]+(j-k)*(a[k+1]-a[k])).toFixed(3)
}
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">八条减七条，保留全部 32 组配对差</div>
    <div class="controls"><button type="button" v-for="(label,j) in lengths" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,j) in ['普通调用','图重放','更新后调用']" :key="label" :aria-pressed="mode===j" @click="mode=j">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,j) in ['第一组','另一个进程']" :key="label" :aria-pressed="source===j" @click="source=j">{{ label }}</button></div>
    <div class="canvas">
  <div class="note">历史长 {{snap.length}}，纵轴上下界 ±{{extent.toFixed(2)}} µs</div>
  <div class="plot"><div v-for="(v,k) in points" :key="k"><i :class="{neg:v<0}" :style="{height:Math.abs(v)*50/extent+'%'}"></i></div></div>
  <div class="note">零线上方表示八条较慢，下方表示八条较快。横向按配对次序。</div>
</div>
<div class="result" aria-live="polite">中位差 {{q(.5)}} µs，四分位区间 [{{q(.25)}}, {{q(.75)}}]。<br>只读普通调用中，七条启动 {{snap.kernels[7].length}} 个内核，八条启动 {{snap.kernels[8].length}} 个。</div>
  </div>
  <figcaption>切换历史长度时纵轴会调整。四分位点按排序下标 31p 线性插值，表示采样离散程度。</figcaption>
</figure>
</template>

<style scoped>
.plot{display:flex;gap:2px;height:128px;position:relative}.plot:before{content:"";position:absolute;inset:50% 0 auto;border-top:1px solid var(--vp-c-text-2)}.plot div{flex:1;position:relative}.plot i{background:var(--tone);width:100%;position:absolute;bottom:50%}.plot i.neg{bottom:auto;top:50%;background:var(--alert)}
</style>
