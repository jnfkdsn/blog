<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const ix = ref(1)
const steps=[1,2,3,4,6,8]
const lines=[
  ['固定次数',[156,196,219,226,232,236],[256,512,768,1024,1536,2048],'var(--blue)'],
  ['置信早停',[156,221,234,236,236,236],[256,448,542,557,557,557],'var(--sand)'],
  ['动态追加',[156,226,234,235,236,236],[256,455,571,604,606,606],'var(--sea)']
]
const x = v=>38+v/2048*252, y=v=>158-(v-150)*1.56
const hi=[156,229,236,236,236,236]
</script>

<template>
  <figure class="restore-fig">
    <strong>推理质量与实际支出 · 256 道题</strong>
    <svg viewBox="0 -10 312 210" role="img" aria-label="三种策略在六档预算下实际使用的候选数与答对题数">
      <g fill="currentColor" font-size="12">
        <text x="9" y="3">答对题数</text>
        <g v-for="v in [150,180,210,240]" :key="v"><line x1="35" x2="294" :y1="y(v)" :y2="y(v)" stroke="currentColor" opacity=".23"/><text x="30" :y="y(v)+4" text-anchor="end">{{v}}</text></g>
        <text v-for="v in [0,512,1024,1536,2048]" :key="v" :x="x(v)" y="174" text-anchor="middle">{{v}}</text>
        <text x="294" y="195" text-anchor="end">已验证的候选数</text>
      </g>
      <g v-for="([name,s,c,color],j) in lines" :key="name" :stroke="color" fill="none">
        <polyline :points="s.map((v,i)=>x(c[i])+','+y(v)).join(' ')" stroke-width="2" :stroke-dasharray="j===1?'5 2':''" />
        <circle v-for="(v,i) in s" :key="i" :cx="x(c[i])" :cy="y(v)" r="2.1" :fill="color"/>
        <circle :cx="x(c[ix])" :cy="y(s[ix])" :r="8-j" stroke-width="1.8"/>
      </g>
    </svg>
    <div class="opts"><button v-for="(v,i) in steps" :key="v" :aria-label="'平均上限 '+v+' 份'" :aria-pressed="ix===i" @click="ix=i">{{v}}</button></div>
    <div>每组上限 {{steps[ix]*8}} 份，预知答案可答对 {{hi[ix]}} 题。</div>
    <div v-for="[name,s,c,color] in lines" :key="name" :style="{color}" class="reading"><b>{{name}}</b><span>{{c[ix]}} 份</span><span>对 {{s[ix]}} 题</span></div>
    <figcaption>按钮为每题平均预算。空心圆标记所选档位，有些点重合。纵轴从 150 开始。候选用量只算实际请求的部分。</figcaption>
  </figure>
</template>

<style scoped>
.reading{display:flex;flex-wrap:wrap;justify-content:space-between;font-size:.82rem;gap:.24rem;margin-top:.42rem}
</style>
