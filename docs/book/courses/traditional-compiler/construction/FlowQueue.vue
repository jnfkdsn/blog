<script setup>
import { ref, computed } from 'vue'
import MarkGraph from './MarkGraph.vue'
const edges = { A:['B1'],B1:['B2','B3'],B2:['B4','B5'],B3:[],B4:['B3'],B5:['B1'] }
const ids = Object.keys(edges)
const pred = b => ids.filter(p => edges[p].includes(b))
const label = n => ['∅','d₀','d₁','d₀, d₁'][n]
const steps = []
const out = Object.fromEntries(ids.map(b => [b,0]))
const queue = [...ids]
while (queue.length) {
  const before = queue.join(' · ')
  const b = queue.shift()
  const old = out[b]
  const input = pred(b).reduce((n,p) => n | out[p], 0)
  out[b] = b === 'A' ? 1 : b === 'B2' ? 2 : input
  const added = []
  if (old !== out[b]) for (const q of edges[b]) {
    if (!queue.includes(q)) { queue.push(q); added.push(q) }
  }
  steps.push({b, before, after:queue.join(' · '), input:label(input), old:label(old), next:label(out[b]),
    labels:Object.fromEntries(ids.map(k => [k,label(out[k])])), added})
}
const i = ref(0)
const f = computed(() => steps[i.value])
</script>
<template>
  <figure class="work" aria-label="到达定义的队列求解">
    <MarkGraph :focus="f.b" :labels="f.labels" :witness="f.added.map(j=>f.b+j)"
               :alt="'本次处理 '+f.b+'，更新后各块出口 '+ids.map(b=>b+' '+f.labels[b]).join('，')"/>
    <div>
      <b>第 {{ i+1 }} / {{ steps.length }} 次 · 处理 {{ f.b }}</b>
      <div class="actions">
        <button :disabled="i===0" @click="i--">上一步</button>
        <button :disabled="i===steps.length-1" @click="i++">下一步</button>
        <button @click="i=5">看回边</button>
        <button @click="i=0">重来</button>
      </div>
      <div aria-live="polite">
        <div>原队列　{{ f.before }}</div>
        <div>入口　{{ f.input }}</div>
        <div>出口　{{ f.old }} → <strong>{{ f.next }}</strong></div>
        <div>新队列　{{ f.after || '空' }}</div>
        <div class="why">{{ f.added.length ? '出口改变，重新排入 '+f.added.join('、')+'。' :
          f.old===f.next ? '出口没变，后继无需重算。' : f.b==='B3' ? '返回块没有后继。' : '出口改变，后继都已经在队列里。' }}</div>
      </div>
    </div>
  </figure>
</template>
<style scoped>
.work{margin:1.3rem 0;display:grid;gap:14px;align-items:center;border:1px solid var(--vp-c-divider);border-radius:14px;padding:16px 12px;font-size:14px;line-height:1.9}
.actions{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0}
button{padding:4px 8px;color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft);font-weight:600;border-radius:6px}
button:disabled{opacity:.45;cursor:default}
.why{margin-top:8px;color:var(--vp-c-text-2);min-height:3.8em}
@media(min-width:640px){.work{grid-template-columns:1.05fr 1fr}}
</style>
