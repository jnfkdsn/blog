<script setup>
import {ref,computed} from 'vue'
import './diagrams.css'
// Host and device endpoints relative to 'service', in ns. IDs index results/activity.json.
const records=[
 ['查询投影',10535,2607191,2621191,2644981,2680174,'Kernel2'],
 ['写 K',10882,3263382,3275704,3295105,3298574,'index_elementwise_kernel'],
 ['写 V',10891,3286238,3294235,3312134,3314877,'index_elementwise_kernel'],
 ['读页',10908,3365055,3378462,3400368,3404909,'BatchPrefillWithPagedKVCacheKernel'],
 ['词表投影',29594,34195763,34206149,34242573,36742852,'Kernel2']
]
const index=ref(0), r=computed(()=>records[index.value])
function bar(i) {
 const [, ,origin,,,end]=r.value
 return {left:100*(r.value[i]-origin)/(end-origin)+'%',width:100*(r.value[i+1]-r.value[i])/(end-origin)+'%'}
}
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">第一轮的启动 API 与设备活动</div>
  <div class="controls"><button v-for="(a,i) in records" :aria-pressed="index===i" @click="index=i">{{a[0]}}</button></div>
  <div class="readout">主机 · 关联号 {{r[1]}} <b>{{((r[3]-r[2])/1000).toFixed(3)}} µs</b></div>
  <div class="lane"><i :style="bar(2)"></i></div>
  <div class="readout">GPU · 流 13 <b>{{((r[5]-r[4])/1000).toFixed(3)}} µs</b></div>
  <div class="lane"><i :style="bar(4)"></i></div>
  <div class="readout note"><span>0</span><span>{{((r[5]-r[2])/1000).toFixed(3)}} µs</span></div>
  <div class="result" aria-live="polite">{{r[0]}} · {{r[6]}}<br>主机 {{r[2]}}–{{r[3]}} ns<br>设备 {{r[4]}}–{{r[5]}} ns</div>
 </div>
 <figcaption>每次选取一个启动，两条轨道共用当前刻度，左端是该 API 的起点。切换操作会缩放时间轴。位置按报告显示，不用两条轨道的间距估算启动延迟。</figcaption>
</figure>
</template>
<style scoped>.lane i{min-width:1px}.lane:nth-of-type(6) i{background:var(--vp-c-warning-1)}</style>
