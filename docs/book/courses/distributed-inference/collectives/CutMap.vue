<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const split=ref(false), fb=ref(false)
const host=computed(()=>split.value?[0,1,0,1]:[0,0,1,1])
const nodes=[[60,38],[60,134],[252,38],[252,134]]
const cross=(a,b)=>host.value[a]!==host.value[b]
</script>
<template>
  <figure class="di" data-demo="CutMap">
<div class="choose"><button :aria-pressed="!split" @click="split=false">按级放置</button><button :aria-pressed="split" @click="split=true">拆开两组</button></div>
<svg viewBox="0 0 312 176" role="img" aria-label="两级的求和方向与交接路径，虚线跨机">
<rect v-for="h in [0,1]" :key="h" :x="split?7:7+156*h" :y="split?4+96*h:4" :width="split?298:142" :height="split?72:168" fill="var(--vp-c-bg)" stroke="var(--line)" rx="10"/>
<g v-for="([a,b],i) in [[0,1],[2,3],[0,2],[1,3]]" :key="i" :style="{color:cross(a,b)?'var(--warm)':'var(--accent)'}">
<line :x1="nodes[a][0]" :y1="nodes[a][1]" :x2="nodes[b][0]" :y2="nodes[b][1]" stroke="currentColor" stroke-width="2.5" :stroke-dasharray="cross(a,b)?'6 4':null"/>
<rect :x="(nodes[a][0]+nodes[b][0])/2-35" :y="(nodes[a][1]+nodes[b][1])/2-11" width="70" height="22" fill="var(--vp-c-bg)" rx="6"/>
<text :x="(nodes[a][0]+nodes[b][0])/2" :y="(nodes[a][1]+nodes[b][1])/2+5" text-anchor="middle" fill="currentColor">{{i<2?'↕ 28 M':'M →'}}</text>
</g>
<g v-for="([x,y],i) in nodes" :key="'n'+i"><rect :x="x-37" :y="y-15" width="74" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--line)" rx="7"/><text :x="x" :y="y+5" text-anchor="middle" fill="currentColor">秩 {{i}} · {{host[i]?'右':'左'}}</text></g>
</svg>
<div class="choose"><button :aria-pressed="fb" @click="fb=!fb">计入词元返回</button></div>
<div v-if="fb" class="flow"><span>2 → 0 · {{split?'机内':'跨机'}}</span><span>0 → 1 · {{split?'跨机':'机内'}}</span></div>
<div class="readout" aria-live="polite">左 → 右　{{split?56:2}} M{{fb&&split?' + 4 B':''}}<br>右 → 左　{{split?'56 M':fb?'4 B':'0 B'}}</div>
<figcaption>每个框是一台机器，虚线跨机。上下双箭头标每方向的合计，横向单箭头传递激活。返回路径另列。</figcaption>
  </figure>
</template>
<style scoped>
.di svg{display:block; width:100%;max-width:490px;margin:0 auto 12px;font-size:14px}
</style>
