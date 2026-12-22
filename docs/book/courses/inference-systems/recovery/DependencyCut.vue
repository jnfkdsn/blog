<script setup>
import { computed, ref } from 'vue'
import './trace.css'
const mode = ref(0)
const restore = ref(false)
const xy = (l, i) => [24 + (i - 1) * 46, 22 + 60 * l]
const graph = computed(() => {
  const edges = [], nodes = new Map()
  function add(l, i, kind, child) {
    const id = l * 10 + i
    if (child) edges.push([...xy(...child), ...xy(l,i)])
    if (nodes.has(id)) return
    nodes.set(id, kind)
    if (l === 0 && mode.value < 3 && i >= 4 && i < 4 + mode.value) {
      nodes.set(id, 'saved')
      return
    }
    if (l === 0) add(1, i, 'compute', [l,i])
    if (l === 1) for (let j = Math.max(1, i-2); j<=i; j++) add(2,j,'input',[l,i])
  }
  const shared = mode.value === 3
  const first = mode.value === 4 ? 1 : (restore.value ? 5 : 4)
  for (let i=first;i<=6;i++) add(shared?2:0, i, shared?'input':'kv')
  if (restore.value) {
    for (const i of [5,6]) add(2,i,'input')
  } else {
    // The final residual and query still need h1[6] even with shared KV.
    add(1,6,'compute')
  }
  const rows = [...nodes.entries()].filter(([,v])=>v==='input').map(([k])=>k%10).sort()
  return {nodes,edges,rows}
})
const label = ['二层 KV','一层输出','原始输入']
const names = {input:'读',kv:'算',compute:'算',saved:'存'}
</script>

<template>
<figure class="restore-fig cut">
  <strong>读完位置 6 后，要恢复哪些计算？</strong>
  <div class="opts" role="group" aria-label="恢复任务">
    <button v-for="(a,i) in ['重算第 6 行输出','准备接收第 7 行']" :key="a" :aria-pressed="restore===!!i" @click="restore=!!i">{{a}}</button>
  </div>
  <div class="opts" role="group" aria-label="缓存与模型">
    <button v-for="(a,i) in ['普通窗口','已存 KV₂[4]','已存 KV₂[4,5]','跨层共享','第二层全局']" :key="a" :aria-pressed="mode===i" @click="mode=i">{{a}}</button>
  </div>
  <svg viewBox="-52 0 328 169" role="img" aria-label="上排是第二层独立的键值，中排是第一层输出，下排是输入位置。连线表示仍需计算的依赖。">
    <line v-for="([x,y,u,v],i) in graph.edges" :key="i" :x1="x" :y1="y" :x2="u" :y2="v" stroke="var(--vp-c-text-2)" opacity=".56"/>
    <g v-for="l in [0,1,2]" :key="l">
      <text x="-50" :y="26+60*l" font-size="12" fill="currentColor">{{label[l]}}</text>
      <g v-for="i in 6" :key="i" :transform="'translate('+xy(l,i).join(',')+')'" :class="graph.nodes.get(l*10+i)">
        <title>{{label[l]}} {{i}}</title>
        <rect x="-19" y="-12" width="38" height="24" rx="5"/>
        <text text-anchor="middle" y="4" font-size="12">{{names[graph.nodes.get(l*10+i)] || ''}}{{i}}</text>
      </g>
    </g>
  </svg>
  <div class="note" aria-live="polite">本次要读位置 {{graph.rows.join('、')}}。{{mode===3 ? '两层共读第一层的键值，图中归到下排。' : (restore ? '上排只需留下第 7 行会读到的旧键值。' : '查询和残差还要用第一层的第 6 行。')}}</div>
  <figcaption>“存”表示直接取已有值，“算”表示要重新生成。省略底排到第一层键值的逐行投影和最终的输出计算。灰格无需访问。</figcaption>
</figure>
</template>
<style scoped>
.cut svg {max-width:510px}
.cut rect {fill:var(--vp-c-bg);stroke:var(--vp-c-divider)}
.cut text {fill:var(--vp-c-text-2)}
.input rect {fill:var(--water);stroke:var(--sea)}
.input text {fill:var(--sea)}
.saved rect {fill:var(--wheat);stroke:var(--sand)}
.saved text {fill:var(--sand)}
.kv rect,.compute rect {fill:var(--sky);stroke:var(--blue)}
.kv text,.compute text {fill:var(--blue)}
</style>
