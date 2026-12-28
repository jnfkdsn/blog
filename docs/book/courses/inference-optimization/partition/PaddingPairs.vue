<script setup>
import {computed,ref} from 'vue'
import '../capture/panels.css'
import first from '../../../../../examples/inference-optimization/results/partition/padding.json'
import repeat from '../../../../../examples/inference-optimization/results/partition/repeat.json'

const props=defineProps({ accounting: Boolean })
const i=ref(5), mode=ref(props.accounting ? 2 : 1), source=ref(props.accounting ? 1 : 0)
const lengths=[129,257,513,1025,2049,2177,3073,3585]
const snap=computed(()=>[first,repeat][source.value].data.samples.find(x=>x.length===lengths[i.value]))
const pairs=computed(()=>snap.value.timings_us[['eager','replay','append'][mode.value]])
const points=computed(()=>pairs.value.map(([a,b])=>b-a))
const uses=ref(100), group=ref(7)
const threshold=computed(()=>props.accounting ? 5000/uses.value : 0)
const bars=computed(()=>points.value.map(v=>v-threshold.value))
const extent=computed(()=>Math.max(.2,...bars.value.map(Math.abs)))
const sum=xs=>xs.reduce((s,x)=>s+x,0)
const avg=computed(()=>sum(points.value)/points.value.length)
const wins=computed(()=>bars.value.filter(v=>v>0))
const losses=computed(()=>bars.value.filter(v=>v<0))
const net=computed(()=>uses.value*avg.value-5000)
function q(p){
 const a=[...points.value].sort((x,y)=>x-y),j=(a.length-1)*p,k=Math.floor(j)
 return (a[k]+(j-k)*(a[k+1]-a[k])).toFixed(3)
}
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">{{accounting?'历史长 2177 · 每组节省的时间能否抵偿准备费':'八条减七条，保留全部 32 组配对差'}}</div>
  <div v-if="!accounting" class="controls">
    <button type="button" v-for="(label,j) in lengths" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button>
  </div>
  <div class="controls">
    <button type="button" v-for="(label,j) in ['普通调用','图重放','更新后调用']" :key="label" :aria-pressed="mode===j" @click="mode=j">{{ label }}</button>
  </div>
  <div class="controls">
    <button type="button" v-for="(label,j) in ['第一组','另一个进程']" :key="label" :aria-pressed="source===j" @click="source=j">{{ label }}</button>
  </div>
  <label v-if="accounting">准备费 5 ms，预计调用 {{uses}} 次，每次需节省 {{threshold.toFixed(2)}} µs
    <input type="range" min="50" max="160" v-model.number="uses">
  </label>
  <div class="canvas">
    <div class="note">{{accounting?'配对差减去每次摊销':'历史长 '+snap.length+'，八条减七条'}}，纵轴 ±{{extent.toFixed(2)}} µs</div>
    <div class="plot" aria-hidden="true">
      <div v-for="(v,k) in bars" :key="k" :class="{focus:accounting&&group===k+1}">
        <i :class="{neg:v<0}" :style="{height:Math.abs(v)*50/extent+'%'}"></i>
      </div>
    </div>
    <div class="note">{{accounting?'上方超过门槛，下方未达门槛。':'零线上方表示八条较慢，下方表示八条较快。'}}横向按配对次序。</div>
    <template v-if="accounting">
      <label>第 {{group}} 组 · 先测{{group%2?'七':'八'}}条
        <input type="range" min="1" :max="points.length" v-model.number="group">
      </label>
      <div>七条 {{pairs[group-1][0].toFixed(2)}} µs，八条 {{pairs[group-1][1].toFixed(2)}} µs</div>
      <div>差 {{points[group-1].toFixed(2)}} µs，扣除摊销后 {{bars[group-1].toFixed(2)}} µs</div>
    </template>
  </div>
  <div v-if="accounting" class="result" aria-live="polite">
    <div>配对差中位数 {{q(.5)}} µs，均值 {{avg.toFixed(3)}} µs</div>
    <div>超过门槛 {{wins.length}} / {{points.length}} 组</div>
    <div>超出量之和 {{sum(wins).toFixed(2)}} µs，缺口之和 {{(-sum(losses)).toFixed(2)}} µs</div>
    <b>按均值估算，{{uses}} 次{{net>=0?'节省':'多花'}} {{Math.abs(net).toFixed(1)}} µs</b>
  </div>
  <div v-else class="result" aria-live="polite">中位差 {{q(.5)}} µs，四分位区间 [{{q(.25)}}, {{q(.75)}}]。<br>只读普通调用中，七条启动 {{snap.kernels[7].length}} 个内核，八条启动 {{snap.kernels[8].length}} 个。</div>
 </div>
 <figcaption v-if="accounting">每根柱子按一次调用折算。拖动预计次数只改变摊销，与每次计时实际连续调用 100 次无关。切换进程可对照相同历史长度的另一批记录。</figcaption>
 <figcaption v-else>切换历史长度时纵轴会调整。四分位点按排序下标 31p 线性插值，表示采样离散程度。</figcaption>
</figure>
</template>
<style scoped>
.plot{display:flex;gap:2px;height:128px;position:relative}
.plot:before{content:"";position:absolute;inset:50% 0 auto;border-top:1px solid var(--vp-c-text-2)}
.plot div{flex:1;position:relative}
.plot i{background:var(--tone);width:100%;position:absolute;bottom:50%}
.plot i.neg{bottom:auto;top:50%;background:var(--alert)}
.plot div.focus{outline:1px solid var(--vp-c-text-1);outline-offset:1px}
</style>
