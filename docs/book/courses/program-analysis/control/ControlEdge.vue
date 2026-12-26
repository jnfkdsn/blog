<script setup lang="ts">
import { ref, computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'

const nodes = [
  {b:'A',x:148,y:20}, {b:'B1',x:96,y:78}, {b:'B2',x:246,y:78},
  {b:'B3',x:43,y:138}, {b:'B4',x:149,y:138}, {b:'B5',x:96,y:198},
  {b:'Exit',x:171,y:254}
]
const arcs = [[0,1],[0,2],[1,3],[1,4],[3,5],[4,5],[5,6],[2,6]]
const parent = [6,5,6,5,5,6]
const index = ref(0)
const label = (i:number) => nodes[i].b
const chain = (i:number) => {
  const ids=[i]
  while(i!==6){i=parent[i];ids.push(i)}
  return ids
}
const after = computed(()=>chain(arcs[index.value][1]))
const before = computed(()=>chain(arcs[index.value][0]).slice(1))
const added = computed(()=>after.value.filter(i=>!before.value.includes(i)))
const describe = (xs:number[]) => xs.map(label).join('、')
</script>

<template>
  <StudyFigure label="沿控制流边读后支配集合">
    <div class="edges">
      <button v-for="([p,q],i) in arcs.slice(0,4)" :key="q" :aria-pressed="i===index" @click="index=i">{{ label(p) }} → {{ label(q) }}</button>
    </div>
    <div class="layout">
      <svg viewBox="0 0 290 276" role="img" :aria-label="'各边向下，当前边直接控制 '+describe(added)">
        <line v-for="([p,q],i) in arcs" :key="i" :x1="nodes[p].x" :y1="nodes[p].y"
          :x2="nodes[q].x" :y2="nodes[q].y" :class="{selected:i===index}"/>
        <g v-for="(node,i) in nodes" :key="node.b" :transform="'translate('+node.x+' '+node.y+')'" :class="{extra:added.includes(i)}">
          <rect x="-34" y="-16" rx="7" width="68" height="32"/>
          <text y="5" text-anchor="middle">{{ node.b }}</text>
        </g>
      </svg>
      <div aria-live="polite">
        <div>从后继出发必经</div><b>{{ describe(after) }}</b>
        <div>去掉分支原有的严格后支配点</div><b>{{ describe(before) }}</b>
        <div class="sheet">直接控制 <span class="value">{{ describe(added) }}</span></div>
      </div>
    </div>
    <div class="hint">控制流从上向下。粗线表示选择的边，带色边框的块是这条边新增的必经点。</div>
  </StudyFigure>
</template>

<style scoped>
.edges {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin:14px 0}
.layout {display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:16px;align-items:center}
svg{max-width:100%;width:320px;justify-self:center}
line {stroke:var(--muted);stroke-width:1.3} line.selected {stroke:var(--ink);stroke-width:4}
rect {fill:var(--vp-c-bg);stroke:var(--muted)} text {fill:currentColor;font-size:16px}
.extra rect {stroke-width:2.6;stroke:var(--ink)}
.extra text {fill:var(--ink);font-weight:700}
b {display:block;margin:2px 0 12px}
@media(max-width:650px){.layout {grid-template-columns:1fr}.edges {grid-template-columns:1fr 1fr}}
</style>
