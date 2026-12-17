<script setup>
import { ref,computed } from 'vue'
import '../performance/panels.css'
import raw from '../../../../../examples/inference-systems/results/interrupt.txt?raw'
const trials = raw.trim().split('\n').slice(1).map(x=>JSON.parse(x).trace)
const block=ref(2048), reverse=ref(false)
const sample = computed(()=>trials.filter(t=>t.chunk===block.value)[+reverse.value])
const draw = computed(()=>{
  const t = sample.value, arr=t.arrivals.find(v=>v[0]==='2')[1]
  const first=t.turns.find(e=>e.delivered.some(y=>y[0]==='2')).delivered.find(y=>y[0]==='2')[2]
  let peak=0, index=0, previous
  const points=t.turns.map((e,i)=>{
    const at=e.delivered.find(y=>y[0]==='1')[2]
    const gap=at-previous
    if(gap>peak){peak=gap; index=i+1}
    previous=at
    return {at, mixed:e.spans.some(([n,h])=>n==='2' && h<2048)}
  })
  return {points,arr,first,peak,index}
})
const place=t=>({left:t/1175*100+'%'})
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">每块上限
        <button v-for="n in [128,512,2048]" :key="n" :aria-pressed="block===n" @click="block=n">{{n}}</button>
      </div>
      <div class="opts">
        <button v-for="(s,j) in ['第一趟','反序第二趟']" :key="s" :aria-pressed="reverse===!!j" @click="reverse=!!j">{{s}}</button>
      </div>
      <div>短请求 1 的交付时刻</div>
      <div class="strip"><i v-for="(p,j) in draw.points.filter(p=>p.at<1175)" :key="j" :style="place(p.at)" :class="{mixed:p.mixed}"/></div>
      <div>长提示从实际发出到首个输出</div>
      <div class="strip"><span :style="{...place(draw.arr),width:(draw.first-draw.arr)/1175*100+'%'}"/></div>
      <div class="line"><small>0 ms</small><small>1175 ms</small></div>
      <div aria-live="polite">短请求第 {{draw.index-1}} 到 {{draw.index}} 项间隔最长
        <br><output>{{draw.peak.toFixed(1)}} ms · 长请求等了 {{(draw.first-draw.arr).toFixed(1)}} ms</output>
      </div>
    </div>
    <figcaption>同一时间轴只画开始的 1175 ms。长竖线标出同轮还处理长提示的交付。最长间隔按请求 1 的全部 32 项计算。</figcaption>
  </figure>
</template>
<style scoped>
.strip{height:32px;position:relative;background:var(--vp-c-default-soft);border-radius:3px;margin:7px 0 12px}
.strip i,.strip span{position:absolute;background:var(--vp-c-brand-1);height:40%;top:30%;width:2px}
.strip i.mixed{top:7%;height:86%}
.strip span{background:var(--vp-c-warning-1)}
</style>
