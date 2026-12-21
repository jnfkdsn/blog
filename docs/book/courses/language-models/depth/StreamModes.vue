<script setup>
import { ref, computed } from 'vue'
import '../experts/figures.css'
const a = ref(.75)
const n = ref(4)
const values = computed(() => Array.from({length:n.value+1}, (_,i) => {
  const diff = 2*(2*a.value-1)**i
  return [1+diff,1-diff]
}))
const x = i => 28+36*i
const y = v => 151-30*v
const line = j => values.value.map((p,i)=>x(i)+','+y(p[j])).join(' ')
</script>

<template>
  <figure class="exp-figure stream">
    <strong>两条残差流反复混合，关闭子层更新</strong>
    <div class="controls">
      <button v-for="v in [1,.75,.5,.25,0]" :key="v" :aria-pressed="a===v" @click="a=v">a = {{v}}</button>
    </div>
    <label class="range">直接传递 {{n}} 次
      <input type="range" min="1" max="8" v-model.number="n">
    </label>
    <svg viewBox="0 0 344 210" role="img" aria-label="每次混合后两条流的值，虚线为不变的平均值">
      <g v-for="v in [3,2,1,0,-1]" :key="v">
        <text x="14" :y="y(v)+4">{{v}}</text>
        <path :d="'M26 '+y(v)+' H326'" stroke="currentColor" :opacity="v===1 ? .7 : .14" :stroke-dasharray="v===1?'4 3':'none'"/>
      </g>
      <g v-for="(_,i) in values" :key="i"><text :x="x(i)" y="202">{{i}}</text></g>
      <polyline v-for="j in [0,1]" :key="j" :points="line(j)" fill="none" :stroke="j?'var(--vp-c-warning-1)':'var(--vp-c-brand-1)'" stroke-width="2"/>
      <g v-for="(p,i) in values" :key="i">
        <circle :cx="x(i)" :cy="y(p[0])" r="5" fill="var(--vp-c-brand-1)" />
        <rect :x="x(i)-3" :y="y(p[1])-3" width="6" height="6" fill="var(--vp-c-warning-1)" />
      </g>
      <text x="171" y="15">初始值 (3, −1) · 均值 1</text>
    </svg>
    <div class="pair" aria-live="polite">
      <div class="tile on">● 第一条 {{values[n][0].toFixed(3)}}</div>
      <div class="tile near">■ 第二条 {{values[n][1].toFixed(3)}}</div>
    </div>
    <figcaption>横轴为混合次数。每次保留自身的比例为 a，取另一条的比例为 1 − a。{{a===.5?'两条线从第一次起完全重合。':a===0?'两条流只交换位置。':a<.5?'两路交替领先，距离逐步缩小。':a===1?'两条流各自保持原值。':'两条流逐步靠近，但先后次序不变。'}}</figcaption>
  </figure>
</template>

<style scoped>
.stream svg {display:block;margin:auto;width:100%; max-width:480px;fill:currentColor;font-size:13px;text-anchor:middle}
</style>
