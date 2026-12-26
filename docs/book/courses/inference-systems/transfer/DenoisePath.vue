<script setup>
import { ref,computed } from 'vue'
import '../recovery/trace.css'
const n=ref(8)
const large=ref(false)
const values = computed(()=>{
  const a=[[0,1]]
  let scale=1
  for(let i=1;i<=n.value;i++){
    const step=large.value?(i===1 ? .5 : .5/(n.value-1)):1/n.value
    scale*=Math.cos(step*Math.PI/2)
    a.push([a[i-1][0]+step,scale])
  }
  return a
})
const xy=([t,s])=>[36+t*246,161-138*s]
const line=computed(()=>values.value.map(p=>xy(p).join(',')).join(' '))
const last=computed(()=>values.value.at(-1)[1])
</script>
<template>
  <figure class="restore-fig">
    <strong>从噪声到样本 · 每一步后的标准差</strong>
    <div class="opts">
      <button :aria-pressed="!large" @click="large=false">等角分步</button>
      <button :aria-pressed="large" @click="large=true">第一步走一半</button>
    </div>
    <div class="opts">
      <button v-for="i in [4,8,16,32]" :key="i" :aria-pressed="n===i" @click="n=i">{{ i }} 步</button>
    </div>
    <svg viewBox="0 0 308 194" role="img" aria-label="横轴为走过的角度，纵轴为标准差。第一步过大会使标准差下降，后来的小步无法把它升回来。">
      <g fill="currentColor" font-size="12">
        <g v-for="s in [0,.25,.5,.75,1]" :key="s">
          <text x="29" :y="165-138*s" text-anchor="end">{{ s }}</text>
          <line x1="36" x2="282" :y1="161-138*s" :y2="161-138*s" stroke="currentColor" opacity=".2"/>
        </g>
        <path d="M36 23H282" stroke="var(--sand)" stroke-width="2" stroke-dasharray="4 3"/>
        <text x="281" y="14" text-anchor="end" fill="var(--sand)">目标 1</text>
        <polyline :points="line" fill="none" stroke="var(--sea)" stroke-width="2"/>
        <circle v-for="(p,i) in values" :key="i" :cx="xy(p)[0]" :cy="xy(p)[1]" r="2.7" fill="var(--sea)"/>
        <text x="36" y="181">0°</text><text x="159" y="181" text-anchor="middle">已走 45°</text><text x="282" y="181" text-anchor="end">90°</text>
      </g>
    </svg>
    <div class="note" aria-live="polite">最终标准差 {{ last.toFixed(4) }}，分布距离 {{ (1-last).toFixed(4) }}。</div>
    <figcaption>每个圆点对应一次更新的边界。横轴是已走过的角度，当前噪声角度从 90° 减到 0°。只画这个高斯模型的解析结果。</figcaption>
  </figure>
</template>
