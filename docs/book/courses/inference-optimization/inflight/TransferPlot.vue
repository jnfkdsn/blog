<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import lane from '../../../../../examples/inference-optimization/results/inflight/lane.json'
import repeat from '../../../../../examples/inference-optimization/results/inflight/repeat.json'
const file=ref(0), mode=ref(4), size=ref(1)
const pick=ref(6)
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
// One ordered copy in each direction per batch. Kernel count can vary.
const spans=computed(()=>rows.value[0].map(([a],i)=>{
 const [b,dt]=rows.value[2][i]
 return {a,end:b+dt,duration:b+dt-a}
}))
const batch=computed(()=>spans.value[pick.value])
const area=computed(()=>spans.value.reduce((s,e)=>s+e.duration,0))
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
    <div class="track"><b>批 {{pick}}</b><div class="lane focus"><i :style="{left:batch.a/(10*axis)+'%',width:batch.duration/(10*axis)+'%'}"></i></div></div>
    <input aria-label="查看第几批的在途时间，批号从零起" type="range" min="0" :max="spans.length-1" v-model.number="pick" />
    <div aria-live="polite">
     <div class="readout"><span>批 {{pick}} · {{(batch.a/1000).toFixed(3)}} → {{(batch.end/1000).toFixed(3)}} ms</span><strong>在途 {{(batch.duration/1000).toFixed(3)}} ms</strong></div>
     <div class="pair">
       <div>单批平均在途时间<br><b>{{(area/spans.length/1000).toFixed(3)}} ms</b></div>
       <div>平均在途批数<br><b>{{(area/len).toFixed(3)}} 批</b></div>
     </div>
    </div>
    <div class="result" aria-live="polite">{{m}} 整组轨迹跨度 {{(len/1000).toFixed(3)}} ms，折合 {{(1e6*spans.length/len).toFixed(1)}} 批/秒<br>与计算重叠的上传 {{common(rows[0])}} ms，下载 {{common(rows[2])}} ms<br>另测 20 轮的事件时间中位数 {{median.toFixed(3)}} ms</div>
  </div>
  <figcaption>横轴起点是第一次上传开始。128 行用 5 ms 标尺，1024 行用 18 ms 标尺，同一行数下各模式可直接比较。上方每段是一次设备活动，128 行时每批计算留下两个内核区间。下方色条从选中批的上传开始延伸到下载结束，含中间等待。切换方案比较同一批。</figcaption>
</figure>
</template>

<style scoped>
.track{display:grid;grid-template-columns:34px 1fr;align-items:center;margin:4px 0}.track .lane{height:25px}.track .lane i{border-radius:1px}.track .focus{height:12px}.track .focus i{background:var(--alert)}.readout{margin-left:34px}
</style>
