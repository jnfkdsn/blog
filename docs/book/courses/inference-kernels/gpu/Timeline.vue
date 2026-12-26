<script setup>
import { computed, ref } from 'vue'
import source from '../../../../../examples/inference-kernels/results/first.json'
import './panels.css'
const batch = ref('halves')
const picked = ref(1)
const events = computed(()=>source[batch.value])
const kernels = computed(()=>events.value.filter(e=>e.grid))
const focus = computed(()=>kernels.value[picked.value])
const send = computed(()=>events.value.find(e=>e.name==='cudaLaunchKernel' && e.correlation===focus.value.correlation))
const tracks = computed(()=>[
 ['SDPA',events.value.filter(e=>e.name.startsWith('aten'))],
 ['主机启动',events.value.filter(e=>e.name==='cudaLaunchKernel')],
 ['GPU',kernels.value]
])
const origin=computed(()=>Math.floor(tracks.value[1][1][0].t/10)*10)
const finish=computed(()=>Math.ceil(Math.max(...kernels.value.map(e=>e.t+e.dur))/10)*10)
function coords(e) {
 const a=origin.value,b=finish.value
 return {left:(Math.max(a,e.t)-a)*100/(b-a)+'%',width:(Math.min(b,e.t+e.dur)-Math.max(e.t,a))*100/(b-a)+'%'}
}
const fmt=n=>n.toFixed(1)
const name=k=>k.name.includes('combine')?'合并':k.name.includes('split')?'分段':'前向'
</script>
<template>
<figure class="ker trace">
 <div class="panel">
  <div class="top">第一层注意力 <span class="label">时间单位 μs</span></div>
  <div class="options"><button v-for="(title,k) in {halves:'两次四条',together:'一次八条'}" :key="k" :aria-pressed="batch===k" @click="picked=0; batch=k">{{title}}</button></div>
  <div class="track"><span/><div class="line label"><span>{{origin}}</span><span>{{finish}}</span></div></div>
  <div class="track" v-for="[label,es] in tracks" :key="label">
   <span>{{label}}</span>
   <div class="rail">
    <span v-for="(e,i) in es" :key="i" :class="{sel:e.correlation===focus.correlation, api:label==='SDPA'}" :style="coords(e)" :title="e.name+' '+fmt(e.t)+' μs'" @click="label==='GPU' && (picked=i)">{{ label==='SDPA'?i+1:'' }}</span>
   </div>
  </div>
  <div class="options"><button v-for="(k,i) in kernels" :key="k.correlation" :aria-pressed="i===picked" @click="picked=i">{{i+1}} · {{name(k)}}</button></div>
  <div class="answer" aria-live="polite">关联号 <b>{{focus.correlation}}</b> · 流 {{focus.stream}} · {{focus.grid.join(' × ')}} 块<br/>主机启动 {{fmt(send.t)}}–{{fmt(send.t+send.dur)}}<br/>设备执行 {{fmt(focus.t)}}–{{fmt(focus.t+focus.dur)}}</div>
 </div>
 <figcaption>各段以第一次 SDPA 调用开始为零点，图中截去第一次启动前的大部分主机工作。高亮同一次启动与执行。跨轨道相差几微秒的事件，仅凭位置难以判定先后。两张图的横轴范围不同。</figcaption>
</figure>
</template>
<style scoped>
.track{display:grid;grid-template-columns:64px 1fr;align-items:center;font-size:13px;margin:5px 0}
.rail{position:relative;background:var(--vp-c-bg-soft);height:24px}
.rail span{position:absolute;display:block;top:1px;bottom:1px;background:var(--hint);border-radius:3px;min-width:1px;opacity:.64}
.rail .api{background:var(--tile);color:var(--ac);text-align:center;opacity:1;border-left:2px solid var(--ac)}
.rail .sel{background:var(--amber);opacity:1}
.track:nth-last-of-type(3) .rail span{cursor:pointer}
</style>
