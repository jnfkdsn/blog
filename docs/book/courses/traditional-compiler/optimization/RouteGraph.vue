<script setup>
import { computed, ref } from 'vue'
import log from '../../../../../examples/traditional/first/results/opt-propagation.txt?raw'

const labels = ['原图', '传播', '修复', '清理']
const notes = [
  'B3 有两条入边。沿 B1 直接来取 v1.2，经过 B2 来取 v1.3。',
  '虚线仍写在分支里，但条件已确定。B3 的 φ 仍记录两条入边。',
  '删掉两条虚线。B3 留下，唯一输入是 7。B4 和其中的调用一起消失。',
  '沿实线走到 ret 8。无用的赋值已清掉，四次跳转仍在。'
]
// Read the actual changing snapshots, omitting unchanged passes and the following function.
const frames = []
let block
for (const line of log.split('route input\n')[1].split('share input')[0].split('\n')) {
  if (!line || line.startsWith('route ')) { block = null; continue }
  if (line === 'A') frames.push({})
  if (!line.startsWith(' ')) {
    block = line
    frames[frames.length - 1][block] = []
  } else if (block) frames[frames.length - 1][block].push(line.trim())
}
const step = ref(0)
const frame = computed(() => frames[step.value])
const points = { A:[92,22], B1:[92,78], B2:[205,135], B3:[92,192], B4:[39,258], B5:[174,258] }
const paths = [
  ['A','B1','M92 39 V57'], ['B1','B2','M128 78 H205 V114'],
  ['B2','B3','M205 152 V192 H132'], ['B1','B3','M92 95 V171',true],
  ['B3','B4','M76 209 L43 238',true], ['B3','B5','M111 209 L167 238']
]
const edges = computed(() => paths.filter(([from,to]) => frame.value[from].some(l => l.split(' ').includes(to))))
const selected = ref('B3')
</script>
<template>
  <figure class="route" aria-label="route 的控制流和各块的真实指令">
    <div class="controls">
      <button v-for="(s,i) in labels" :key="s" :aria-pressed="i===step" @click="step=i">{{ s }}</button>
    </div>
    <div class="panel">
      <svg viewBox="0 0 250 286" role="img" :aria-label="edges.map(([p,q]) => p+' 到 '+q).join('，')">
        <defs><marker id="routeTip" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L6 3L0 6Z" fill="currentColor"/></marker></defs>
        <path v-for="[p,q,d,off] in edges" :key="p+q" :d="d" fill="none" stroke="currentColor"
              :stroke-dasharray="step===1 && off ? '4 5' : undefined" stroke-width="1.6" marker-end="url(#routeTip)"/>
        <g v-for="([x,y],b) in points" :key="b" :transform="'translate('+x+' '+y+')'" :opacity="frame[b]?1:0.32">
          <rect x="-35" y="-16" width="70" height="32" rx="7" stroke="currentColor" :class="{here:selected===b}"/>
          <text y="5" text-anchor="middle">{{ frame[b] ? b : '已删' }}</text>
        </g>
      </svg>
      <div class="readout">
        <div>选择基本块查看指令</div>
        <div class="controls">
          <button v-for="b in Object.keys(points)" :key="b" :aria-pressed="b===selected" @click="selected=b">{{ b }}</button>
        </div>
        <div class="lines" aria-live="polite">{{ frame[selected]?.join('\n') ?? 'B4 已不可达' }}</div>
      </div>
    </div>
    <figcaption aria-live="polite">{{ notes[step] }}</figcaption>
  </figure>
</template>
<style scoped>
.route{margin:1.5rem 0;padding:14px;border:1px solid var(--vp-c-divider);border-radius:14px;font-size:14px;line-height:1.65}
.controls{display:flex;gap:6px;flex-wrap:wrap;justify-content:center}
button{border:1px solid var(--vp-c-divider);border-radius:7px;padding:4px 10px;font-weight:600;color:var(--vp-c-text-2)}
button[aria-pressed=true]{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);border-color:currentColor}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
.panel{display:grid;gap:12px;align-items:center;margin:12px 0}
svg{width:100%;max-width:245px;margin:auto;color:var(--vp-c-text-2)}
rect{fill:var(--vp-c-bg-soft)}.here{stroke:var(--vp-c-brand-1);stroke-width:2;fill:var(--vp-c-brand-soft)}
text{font:600 15px var(--vp-font-family-mono);fill:var(--vp-c-text-1)}
.readout{min-width:0}.readout .controls{margin:8px 0;justify-content:start}
.lines{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--vp-c-bg-soft);font:13px/1.65 var(--vp-font-family-mono);padding:10px;border-radius:8px;min-height:8.5em}
figcaption{border-top:1px solid var(--vp-c-divider);padding-top:10px;min-height:4em}
@media(min-width:600px){.panel{grid-template-columns:0.94fr 1.06fr}}
</style>
