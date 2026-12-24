<script setup>
import { computed, ref } from 'vue'
const nodes = ['t', 'm', 'y']
const labels = ['加法', '行最大值', '减法']
const inputs = { t: ['x', 'b'], m: ['t'], y: ['t', 'm'] }
const selected = ref(['t', 'y'])
const pair = ref(false)
const has = n => selected.value.includes(n)
function toggle(n) {
  if (!has(n)) selected.value.push(n)
  else if (selected.value.length > 1) selected.value = selected.value.filter(v => v !== n)
}
const shape = computed(() => {
  const owner = n => has(n) ? 'G' : n
  const args = new Set()
  const exports = new Set()
  const edges = new Set()
  for (const n of nodes) {
    for (const u of inputs[n]) {
      if (has(n) && !has(u)) args.add(u)
      if (!has(n) && has(u)) exports.add(u)
      if (nodes.includes(u) && owner(u) !== owner(n)) {
        edges.add(owner(u) + owner(n))
      }
    }
  }
  for (const u of pair.value ? ['y','t'] : ['y']) if (has(u)) exports.add(u)
  const order = [...new Set(nodes.map(owner))]
  const cycle = edges.has('Gm') && edges.has('mG')
  const pos = order.map((v, i) => ({v, x: 180 + (i - (order.length-1)/2) * (order.length === 2 ? 190 : 130)}))
  const signature = 'G(' + [...args].join(', ') + ') → ' + nodes.filter(n=>exports.has(n)).join(', ')
  return {signature, cycle, pos, order: order.join(' → ')}
})
</script>

<template>
  <figure class="region-cut">
    <div class="instruction">选择放进函数 G 的操作，至少保留一项</div>
    <div class="toggles" role="group" aria-label="合并到同一次调用的操作">
      <button v-for="(n,i) in nodes" :key="n" type="button" :aria-pressed="has(n)"
              :disabled="has(n) && selected.length === 1" @click="toggle(n)">
        <b>{{ has(n) ? '✓ ' : '' }}{{ n }}</b>{{ labels[i] }}
      </button>
    </div>
    <svg viewBox="0 0 360 210" role="img" :aria-label="'选中 ' + nodes.filter(has).join('、') +
        (shape.cycle ? '，从 G 经 m 回到 G' : '，缩点后 ' + shape.order)">
      <defs>
        <marker id="region-edge" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="currentColor"/>
        </marker>
      </defs>
      <g class="edges">
        <path d="M82 55H144"/><path d="M212 55H274"/>
        <path d="M50 36 C50 -3 310 -3 310 34"/>
      </g>
      <g v-for="(n,i) in nodes" :key="n" :transform="'translate('+(50+i*130)+',55)'" :class="{selected:has(n)}">
        <rect x="-32" y="-18" width="64" height="36" rx="8"/><text y="6">{{ n }}</text>
      </g>
      <text class="label" x="180" y="106">缩点后</text>
      <g class="edges" v-if="shape.pos.length===3">
        <path d="M82 168H144"/><path d="M212 168H274"/>
        <path d="M50 149 C50 109 310 109 310 147"/>
      </g>
      <path class="edge" v-if="shape.pos.length===2 && !shape.cycle" d="M117 168H239"/>
      <g v-if="shape.cycle" class="cycle">
        <g class="edges">
          <path d="M117 153Q180 118 239 153"/>
          <path d="M243 181Q180 211 121 181"/>
        </g>
        <text x="180" y="130">交出 t</text>
        <text x="180" y="186">交回 m</text>
      </g>
      <g v-for="node in shape.pos" :key="node.v" :transform="'translate('+node.x+',168)'"
         :class="{selected:node.v==='G'}">
        <rect x="-32" y="-18" width="64" height="36" rx="8"/><text y="6">{{ node.v }}</text>
      </g>
    </svg>
    <label><input type="checkbox" v-model="pair"> 模型除 y 外还返回 t</label>
    <figcaption aria-live="polite">
      <strong class="signature">{{ shape.signature }}</strong>
      <div class="order" :class="{error:shape.cycle}">{{ shape.cycle ? '有环，G 和 m 都无法先执行' : '可执行顺序　' + shape.order }}</div>
    </figcaption>
  </figure>
</template>

<style scoped>
.region-cut { --strong:#006657;--tint:#d8f1e9;--warn:#ac4720; margin:22px 0;
  background:var(--vp-c-bg-soft);padding:15px; border-radius:12px; font-size:14px;line-height:1.65 }
:global(.dark .region-cut) {--strong:#98eddb;--tint:#16463e;--warn:#ffad81}
.instruction {color:var(--vp-c-text-2);font-size:13px}
.toggles{display:grid;grid-template-columns:1fr 1.3fr 1fr;gap:6px;margin:9px auto}
button{background:var(--vp-c-bg);border-radius:7px;padding:5px 2px;min-height:40px;border:1px solid var(--vp-c-divider)}
button b{margin-right:5px}
button[aria-pressed=true]{background:var(--tint);color:var(--strong);border-color:currentColor}
button:focus-visible {outline:2px solid var(--strong);outline-offset:2px}
svg {display:block;width:100%;max-width:430px;margin:0 auto}
rect{fill:var(--vp-c-bg);stroke:var(--vp-c-text-2);stroke-width:1.4}
.selected rect{fill:var(--tint);stroke:var(--strong);stroke-width:2.6}
text{font-size:19px;text-anchor:middle;fill:currentColor;font-weight:600}
text.label{font-size:16px;font-weight:400;fill:var(--vp-c-text-2)}
.selected text{fill:var(--strong)}
.edges path,.edge{stroke:currentColor;stroke-width:2;marker-end:url(#region-edge);fill:none}
.cycle text{font-size:16px}
.cycle,.error {color:var(--warn)}
label{display:flex;align-items:center;gap:8px;cursor:pointer;min-height:37px}
input{appearance:auto;width:16px;height:16px;accent-color:var(--strong)}
figcaption{background:var(--vp-c-bg);padding:10px 13px;border-radius:7px}
.signature{font-family:var(--vp-font-family-mono)}
.order{margin-top:4px}
@media(max-width:470px){.region-cut {padding:12px;font-size:13px}.toggles{gap:4px}}
</style>
