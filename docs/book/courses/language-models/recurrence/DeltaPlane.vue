<script setup>
import {computed,ref} from 'vue'
import './figures.css'
const rho=ref(.6), rate=ref(1)
const state=computed(()=>{
  const x=rho.value, y=Math.sqrt(1-x*x), gap=3-x
  const a=1+x*gap, b=y*gap
  return {x:a,y:b,s:y,now:1+rate.value*x*gap,height:rate.value*b,read:x+rate.value*gap}
})
const target=computed(()=>rho.value===1 ? null : (3-rho.value)/state.value.s)
const px=x=>28+52*x, py=y=>224-52*y
</script>
<template>
  <figure class="rec-figure">
    <strong>一次写入在状态平面中的位置</strong>
    <div class="plot">
      <svg viewBox="0 0 280 248" role="img" aria-label="横轴为旧地址读数，纵轴为状态第二分量。实线上的状态满足新键读出三，虚线上的状态保留旧地址读数一。">
        <defs><clipPath id="delta-area"><rect x="28" y="12" width="236" height="212"/></clipPath></defs>
        <g v-for="i in [0,1,2,3,4]" :key="i">
          <path :d="'M28 '+py(i)+'H264 M'+px(i)+' 12V224'" stroke="var(--vp-c-divider)" />
          <text :x="px(i)" y="241">{{i}}</text>
          <text v-if="i" x="14" :y="py(i)+4">{{i}}</text>
        </g>
        <g clip-path="url(#delta-area)">
          <path :d="'M'+px(1)+' 12V224'" stroke="var(--vp-c-warning-1)" stroke-width="2.2" stroke-dasharray="5,4"/>
          <line :x1="px(state.x-6*state.s)" :x2="px(state.x+6*state.s)" :y1="py(state.y+6*rho)" :y2="py(state.y-6*rho)"
                stroke="var(--vp-c-brand-1)" stroke-width="2.5"/>
          <line :x1="px(1)" :y1="py(0)" :x2="px(state.x)" :y2="py(state.y)" stroke="currentColor" stroke-width="1.4"/>
        </g>
        <circle :cx="px(1)" :cy="py(0)" r="4" fill="currentColor"/>
        <circle :cx="px(state.now)" :cy="py(state.height)" r="5.6" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-bg)" stroke-width="1.4"/>
      </svg>
      <div>
        <label class="range">两键内积 {{rho.toFixed(2)}}
          <input type="range" min="0" max="1" step=".05" v-model.number="rho">
        </label>
        <label class="range">步长 β = {{rate.toFixed(2)}}
          <input type="range" min="0" max="1" step=".05" v-model.number="rate">
        </label>
        <div aria-live="polite">
          旧键目标 1　读到 <strong>{{state.now.toFixed(2)}}</strong><br>
          新键目标 3　读到 <strong>{{state.read.toFixed(2)}}</strong><br>
          当前状态<br>({{state.now.toFixed(2)}}, {{state.height.toFixed(2)}})
        </div>
      </div>
    </div>
    <div class="summary" aria-live="polite">
      <template v-if="target!==null">
        两个目标同时成立的状态是 (1, {{target.toFixed(2)}})。
        <span v-if="target>4">交点高于图中的纵轴刻度 4。两键越接近平行，所需的第二分量越大。</span>
      </template>
      <template v-else>两个键完全相同，却要读出 1 和 3，两条平行线没有交点。</template>
    </div>
    <figcaption>横轴为旧键读数，纵轴为状态第二分量。虚线保留旧键读数 1，彩色实线满足新键读数 3，细线是从 (1, 0) 出发的更新路径。试把内积调到 0 或 1。</figcaption>
  </figure>
</template>
<style scoped>
.plot{display:grid;gap:.5rem;grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));align-items:center}
svg{width:100%; max-width:320px; margin:auto}
text{font-size:12px;fill:currentColor;text-anchor:middle}
</style>
