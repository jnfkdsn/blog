<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const focus=ref(0)
const nodes=['project','shift','square','join']
const cases=[
  ['全部依赖',[0,1,2,3],'两条分支都要等 r。它们之间没有先后约束，能否重叠取决于设备调度。'],
  ['只看流 a',[0,1,3],'流 a 自己保证 project → shift → join。仅凭流内顺序，无法说明 v 已经写好。'],
  ['追踪 ready',[0,2],'流 b 等待 ready，square 才能读取 project 写出的 r。'],
  ['追踪 done',[2,3],'流 a 在 join 前等到 done，才有权读取 square 写出的 v。']
]
const part=computed(()=>cases[focus.value])
const points=[[153,24],[85,102],[221,102],[153,180]]
const edges=[[0,1],[0,2],[1,3],[2,3]]
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">两次跨流等待怎样约束四个内核</div>
    <div class="controls"><button v-for="(c,i) in cases" :key="i" :aria-pressed="focus===i" @click="focus=i">{{c[0]}}</button></div>
    <svg viewBox="0 0 306 205" role="img" aria-label="project 和 join 位于流 a，中间分支 shift 在流 a，square 在流 b。">
      <defs><marker id="flowFork" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="var(--tone)"/></marker></defs>
      <g v-for="([a,b],i) in edges" :key="i" :opacity="part[1].includes(a)&&part[1].includes(b)?1:0.18">
        <line :x1="points[a][0]" :y1="points[a][1]+17" :x2="points[b][0]" :y2="points[b][1]-18" stroke="var(--tone)" stroke-width="2" marker-end="url(#flowFork)" :stroke-dasharray="a===2||b===2?'5 3':''"/>
        <text v-if="i%2===1" x="223" :y="i===1?66:147">{{i===1?'ready':'done'}}</text>
      </g>
      <g v-for="([x,y],i) in points" :key="'n'+i" :opacity="part[1].includes(i)?1:.45">
        <rect :x="x-55" :y="y-16" width="110" height="32" rx="6" fill="var(--sel)" stroke="var(--tone)"/>
        <text :x="x" :y="y+5" text-anchor="middle">{{i===2?'b':'a'}} · {{nodes[i]}}</text>
      </g>
    </svg>
    <div class="result" aria-live="polite">{{part[2]}}</div>
  </div>
  <figcaption>实线表示流内次序，虚线表示事件建立的依赖。切换只突出所选边，同一张图始终保留全部约束。</figcaption>
</figure>
</template>

<style scoped>
svg{display:block;max-width:390px;width:100%;margin:auto} text{fill:var(--vp-c-text-1);font-size:14px}
</style>
