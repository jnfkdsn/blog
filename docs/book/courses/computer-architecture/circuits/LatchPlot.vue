<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const mode=ref(0)
const rows=computed(()=>[
 ['时钟',[2,6,10,14]],
 ['D',[[3,5],[1,4],[4,12]][mode.value]],
 ['锁存器',[[3,5],[2,4],[4,12]][mode.value]],
 ['触发器',[[],[2,10],[10]][mode.value]]
])
function path(edges){
 let v=21,d='M 66 21'
 for(const t of edges){v=21-v;d+=' H '+(66+15*t)+' V '+v}
 return d+' H 306'
}
</script>
<template>
<div class="ckt">
 <div class="bar"><button v-for="(name,i) in ['沿后短脉冲','跨第一个沿','跨第二个沿']" :key="name" :aria-pressed="mode===i" @click="mode=i">{{name}}</button></div>
 <svg viewBox="0 0 315 183" role="img" aria-label="锁存器在高电平时透明，触发器只在上升沿采样">
  <g v-for="x in [96,216]" :key="x"><rect :x="x" y="4" width="60" height="153" fill="var(--tint)"/><path :d="'M '+x+' 0 v160'" stroke="var(--sel)" stroke-dasharray="3 3"/><text :x="x" y="177" text-anchor="middle">↑</text></g>
  <g v-for="([name,edges],i) in rows" :key="name" :transform="'translate(0 '+(8+i*41)+')'">
    <text x="0" y="15">{{name}}</text><path :class="i>1?'on':'line'" :d="path(edges)"/>
  </g>
 </svg>
 <div class="small">初值全为 0。底色表示透明期，虚线是上升沿。只画理想逻辑，略去传播延迟。</div>
 <div class="answer" aria-live="polite">{{['两个上升沿的 D 都是 0，只有锁存器传出了脉冲。','触发器把第一次采到的 1 保持到第二个上升沿。','高电平中的第一次变化先通过锁存器。第二个上升沿才把 1 送到触发器输出。'][mode]}}</div>
</div>
</template>
