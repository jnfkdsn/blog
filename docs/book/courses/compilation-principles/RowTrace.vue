<script setup>
import { computed, ref } from 'vue'
const pair = ref(false)
const j = ref(16)
const columns = Array.from({length:17},(_,i)=>i)
const x = i => i % 13 - 6
const bias = i => (3*i)%11-5
const scores = columns.map(i => x(i) + bias(i))
const high = Math.max(...scores)
const lines = computed(() => {
  const tail = j.value === 16
  if (pair.value) return tail ? ['59–63','68','83–87'] : ['51–55','68','75–79']
  return tail ? ['57–60','65','82–88'] : ['50–53','65','72–78']
})
</script>

<template>
  <figure class="row-trace">
    <div class="modes" role="group" aria-label="CPU 程序的输出要求">
      <button v-for="(label,k) in ['只返回 y','返回 y, t']" :key="k"
              type="button" :aria-pressed="pair===Boolean(k)" @click="pair=Boolean(k)">{{ label }}</button>
    </div>
    <label>第一行，第 {{ j }} 列
      <input type="range" min="0" max="16" step="1" v-model.number="j">
    </label>
    <div class="cells" aria-hidden="true">
      <span v-for="i in columns" :key="i" :class="{here:i===j,peak:scores[i]===high}">{{ scores[i] }}</span>
    </div>
    <div class="key">第 0–15 列一起处理，最后一格单独处理。最大值在第 10 列。</div>
    <div class="trace" aria-live="polite">
      <div class="step">
        <small>第一遍 · 行 {{ lines[0] }}</small>
        <div>读 x 和 b，相加得到 <strong class="score">{{ scores[j] }}</strong></div>
        <div>{{ pair ? '同时写入 out_ptr0[' + j + ']' : '只用于更新行最大值' }}</div>
      </div>
      <div class="high">行 {{ lines[1] }}　{{ pair ? 'out_ptr1' : 'out_ptr0' }}[0] ← {{ high }}</div>
      <div class="step">
        <small>第二遍 · 行 {{ lines[2] }}</small>
        <div class="source">{{ pair ? '读回 out_ptr0['+j+']' : '重读 x 和 b，再做加法' }}，得到 {{ scores[j] }}</div>
        <div class="write">{{ pair ? 'out_ptr2' : 'out_ptr1' }}[{{ j }}] ← {{ scores[j] }} − {{ high }} = {{ scores[j]-high }}</div>
      </div>
      <figcaption>这一格的返回值　y = {{ scores[j]-high }}{{ pair ? '，t = '+scores[j] : '' }}</figcaption>
    </div>
  </figure>
</template>

<style scoped>
.row-trace{--ink:#096559;--tint:#d7f2ea;--peak:#ac5500;padding:16px;border-radius:12px;background:var(--vp-c-bg-soft);margin:24px 0;font-size:14px;line-height:1.7;font-variant-numeric:tabular-nums}
:global(.dark .row-trace){--ink:#97eddb;--tint:#10443c;--peak:#ffc080}
.modes,label{display:flex;gap:8px;align-items:center}
button{min-height:38px;border:1px solid var(--vp-c-divider);background:var(--vp-c-bg);border-radius:7px;padding:4px 12px}
button[aria-pressed=true],.here{background:var(--tint);color:var(--ink);border-color:currentColor;font-weight:600}
button:focus-visible {outline:2px solid var(--ink);outline-offset:2px}
label{margin:12px 0}
input{flex:1;min-width:70px;cursor:pointer;accent-color:var(--ink)}
.cells{display:grid;grid-template-columns:repeat(17,1fr);gap:2px}
.cells span{border-radius:4px;text-align:center;background-color:var(--vp-c-bg);font-size:13px;line-height:2}
.cells .here{box-shadow:inset 0 0 0 2px var(--ink);background:var(--tint)}
.peak{color:var(--peak);font-weight:bold;text-decoration:underline}
.key,small{color:var(--vp-c-text-2);font-size:13px}
.key{margin:6px 0 12px}
.step{border-left:3px solid var(--ink);border-radius:6px;padding:9px 14px;background:var(--vp-c-bg)}
.high{margin:7px 0 7px 14px;color:var(--peak)}
.source,.score{color:var(--ink);font-weight:600}
figcaption{margin-top:10px}
@media(max-width:580px){.cells{grid-template-columns:repeat(9,1fr)}.row-trace{font-size:13px;padding:12px}.step{padding:8px}.cells span{font-size:12px}.cells span:last-child{grid-column:9;grid-row:1/3;display:grid;place-items:center}}
</style>
