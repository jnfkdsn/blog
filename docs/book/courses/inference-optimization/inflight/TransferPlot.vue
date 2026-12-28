<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import lane from '../../../../../examples/inference-optimization/results/inflight/lane.json'
import repeat from '../../../../../examples/inference-optimization/results/inflight/repeat.json'
const file=ref(0), mode=ref(4), size=ref(1)
const m=computed(()=>['serial','pair','split','triple','ahead'][mode.value])
const data=computed(()=>[lane,repeat][file.value].suites[size.value])
const rows=computed(()=>['in','mm','out'].map(k=>data.value.trace[m.value][k]))
const axis=computed(()=>size.value?18:5)
// Each lane has non-overlapping intervals on a single stream.
function common(lane) {
  let us=0
  for (const [a,dt] of lane)
    for (const [b,span] of rows.value[1])
      us+=Math.max(0,Math.min(a+dt,b+span)-Math.max(a,b))
  return (us/1000).toFixed(3)
}
const len=computed(()=>Math.max(...rows.value.flat().map(e=>e[0]+e[1])))
const median=computed(()=>{const ms=data.value.us[m.value].map(e=>e[0]).sort((a,b)=>a-b);return (ms[9]+ms[10])/2000})
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">16 批投影的三条设备轨道</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['首次采集','第二次采集']" :key="label" :aria-pressed="file===i" @click="file=i">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,i) in ['128 行','1024 行']" :key="label" :aria-pressed="size===i" @click="size=i">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,i) in ['serial','pair','split','triple','ahead']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div v-for="(row,i) in rows" :key="i" class="track"><b>{{['上传','计算','下载'][i]}}</b>
     <div class="lane"><i v-for="(e,j) in row" :key="j" :title="e[0]+' μs 开始，持续 '+e[1]+' μs'" :style="{left:e[0]/(10*axis)+'%',width:e[1]/(10*axis)+'%',opacity:i===1?1:.7}"></i></div>
    </div><div class="readout"><span>0</span><span>{{axis/2}} ms</span><span>{{axis}} ms</span></div>
    <div class="result" aria-live="polite">{{m}} 整组轨迹跨度 {{(len/1000).toFixed(3)}} ms<br>与计算重叠的上传 {{common(rows[0])}} ms，下载 {{common(rows[2])}} ms<br>另测 20 轮的事件时间中位数 {{median.toFixed(3)}} ms</div>
  </div>
  <figcaption>横轴起点是第一次上传开始。128 行用 5 ms 标尺，1024 行用 18 ms 标尺，同一行数下各模式可直接比较。每段是一次设备活动，128 行时每批计算留下两个内核区间。</figcaption>
</figure>
</template>

<style scoped>
.track{display:grid;grid-template-columns:34px 1fr;align-items:center;margin:4px 0}.track .lane{height:25px}.track .lane i{border-radius:1px}.readout{margin-left:34px}
</style>
