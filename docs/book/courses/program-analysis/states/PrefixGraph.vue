<script setup lang="ts">
import {ref, computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'

function run(n:number) {
  const path:[string,number][]=[['E.0',n]]
  while(true) {
    path.push(['H.0',n],['H.1',n])
    if (!n) { path.push(['R.0',n],['返回',n]); return path }
    path.push(['B.0',n],['B.1',--n])
  }
}
const step=ref(5)
const paths=[run(0),run(2)]
const limit=paths[1].length-1
const nodes:[string,number,number][]=[['E.0',64,19],['H.0',64,67],['H.1',64,115],['B.0',165,115],['B.1',165,67],['R.0',64,163],['返回',64,211]]
const now=computed(()=>paths.map(path=>path[step.value]))
function seen(p:string) {
  const values=new Set(paths.flatMap(path=>path.slice(0,step.value+1).filter(s=>s[0]===p).map(s=>s[1])))
  return values.size ? '{'+Array.from(values).sort().join(', ')+'}' : '∅'
}
</script>
<template>
  <StudyFigure label="倒计数 · 两次调用的执行与累积">
    <div class="controls">
      <button @click="step=0">回到入口</button>
      <button :disabled="!step" @click="step--">上一步</button>
      <button :disabled="step===limit" @click="step++">下一步</button>
      <b>第 {{step}} 步</b>
    </div>
    <div class="two">
      <svg viewBox="0 0 209 232" role="img" aria-label="H.1 真时经 B.0 减一后回到 H.0，假时进入 R.0">
        <g stroke="var(--muted)" stroke-width="1.6" fill="none">
          <path d="M64 32v165m-4 -6 4 6 4 -6M64 53l-4 -6m4 6 4 -6M64 101l-4 -6m4 6 4 -6M64 149l-4 -6m4 6 4 -6"/>
          <path d="M94 115H134l-6 -4m6 4 -6 4M165 102V81l-4 6m4 -6 4 6M135 67H95l6 -4m-6 4 6 4"/>
        </g>
        <g font-size="14" fill="var(--muted)"><text x="107" y="105">真</text><text x="40" y="144">假</text></g>
        <g v-for="[p,x,y] of nodes" :key="p" :class="{here: now.some(t=>t?.[0]===p)}">
          <rect :x="x-29" :y="y-13" width="58" height="26" rx="6"/>
          <text text-anchor="middle" :x="x" :y="y+5">{{p}}</text>
        </g>
      </svg>
      <div class="sheet">
        <div class="row"><b>位置</b><b>已见 n</b></div>
        <div v-for="[p] in nodes" :key="p" class="row" :class="{value: now.some(t=>t?.[0]===p)}">
          <span>{{p}}</span><span>{{seen(p)}}</span>
        </div>
      </div>
    </div>
    <div class="hint" aria-live="polite">
      <div v-for="(s,i) of now" :key="i">输入 {{2*i}}　{{s ? s[0]+'　n = '+s[1] : '已结束，这一步没有状态'}}</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.two{display:grid;grid-template-columns:1.25fr 1fr;align-items:center;gap:8px}
svg{width:100%;max-height:265px;font:16px var(--vp-font-family-mono)}
rect{fill:var(--vp-c-bg);stroke:var(--line)}
rect + text{fill:currentColor}
.here rect{stroke:var(--ink);stroke-width:2;fill:var(--vp-c-bg)}
.here text{fill:var(--ink);font-weight:700}
.row{display:flex;justify-content:space-between;padding:3px 0;gap:4px;white-space:nowrap}
.row + .row{border-top:1px solid var(--line)}
@media(max-width:500px){.two{grid-template-columns:1fr} .row{padding:1px 8px}svg{max-height:203px}}
</style>
