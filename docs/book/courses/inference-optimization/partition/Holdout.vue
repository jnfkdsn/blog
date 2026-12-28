<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
import first from '../../../../../examples/inference-optimization/results/partition/padding.json'
const i=ref(0),fee=ref(50)
const data=first.data
const w=computed(()=>[[1,1,1,1],[7,1,1,1],[1,1,2,6]][i.value])
function delta(h){
 const a=data.samples.find(x=>x.length===h).timings_us.replay.map(([a,b])=>b-a).sort((x,y)=>x-y)
 return (a[15]+a[16])/2
}
const sum=a=>a.reduce((x,y)=>x+y,0)
const m=sum(data.train)/4,y=sum(data.train.map(delta))/4
const k=sum(data.train.map(h=>(h-m)*(delta(h)-y)))/sum(data.train.map(h=>(h-m)**2))
const rows=computed(()=>data.test.map((h,j)=>({h,w:w.value[j],v:[delta(h),y,y+k*(h-m)]})))
const choose=v=>v>fee.value?7:8
function loss(n){
 return (sum(rows.value.map(({v,w})=>w*(choose(v[n])===choose(v[0])?0:Math.abs(v[0]-fee.value))))/sum(w.value)).toFixed(3)
}
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">不同部署组的权重与单次摊销成本</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['四组等权','短历史较多','长历史较多']" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div><label>准备七条的单次摊销 {{fee}} µs<input type="range" min="0" max="160" step="5" v-model.number="fee"></label>
    <div class="canvas">
<div class="grid"><b>历史 × 权重</b><b>中位差</b><b>行数</b><b>长度</b></div>
<div class="grid" v-for="r in rows" :key="r.h">
  <span>{{r.h}} × {{r.w}}</span><span v-for="(v,n) in r.v" :key="n" :class="{warn:choose(v)!==choose(r.v[0])}">{{choose(v)}}{{choose(v)!==choose(r.v[0])?'*':''}}</span>
</div></div><div class="result" aria-live="polite">按中位差计算的平均选择损失，单位 µs<br>只看行数 {{loss(1)}}　加入长度 {{loss(2)}}</div>
  </div>
  <figcaption>数字是所选容量，星号表示和按实测中位差做出的决定不同。比较的是折算到每次调用的成本。</figcaption>
</figure>
</template>

<style scoped>
.grid{display:grid;grid-template-columns:1.7fr repeat(3,1fr);text-align:center;padding:5px 0}
</style>
