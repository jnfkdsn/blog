<script setup>
import { ref, computed } from 'vue'
import './entry.css'
import first from '../../../../../examples/vllm/results/entry/local-sync/core.txt?raw'
import second from '../../../../../examples/vllm/results/entry/mp-sync/core.txt?raw'
import third from '../../../../../examples/vllm/results/entry/local-auto/core.txt?raw'
import fourth from '../../../../../examples/vllm/results/entry/mp-auto/core.txt?raw'

const mode = ref(0)
const auto = ref(0)
const trace = computed(() => {
  const log = [first, second, third, fourth][mode.value+2*auto.value]
  const events = []
  const pending = []
  for (const r of log.trim().split('\n').map(line=>JSON.parse(line))) {
    let title, detail
    if (r.event==='accepted') {
      if (r.uid.startsWith('D-')) break
      title = '登记'
      detail = r.uid[0]
    } else if (r.event==='scheduled') {
      pending.push(r.seq)
      title = '安排 '+r.seq
      detail = Object.entries(r.counts).map(([k,n])=>k[0]+'×'+n).join('  ') || '零行'
    } else if (r.event==='confirmed') {
      pending.splice(pending.indexOf(r.seq),1)
      title = '确认 '+r.seq
      detail = r.items.map(([key,ids])=>key[0]+'→'+ids.join(',')).join('  ') || '无新增'
    } else continue
    events.push({i:r.i, type:r.event, title, detail, pending:pending.join('、')||'—'})
  }
  return events
})
</script>

<template>
  <figure class="ve" aria-label="根据四份核心运行记录重建批次和未确认的决定">
    <div class="controls">
      <button type="button" v-for="(name,i) in ['同进程','跨进程']" :key="name" :aria-pressed="mode===i" @click="mode=i">{{ name }}</button>
      <span class="dim">／</span>
      <button type="button" v-for="(name,i) in ['同步调度','自动配置']" :key="name" :aria-pressed="auto===i" @click="auto=i">{{ name }}</button>
    </div>
    <div class="event dim"><span>序</span><span>核心</span><span>输入行或新编号</span><span>待确认</span></div>
    <div aria-live="polite">
      <div v-for="r in trace" class="event" :class="{tint:r.type==='scheduled',label:r.type==='confirmed'}" :key="r.i">
        <span class="dim">{{ r.i }}</span><b>{{ r.title }}</b><span class="mono">{{ r.detail }}</span><span>{{ r.pending }}</span>
      </div>
    </div>
    <figcaption>仅显示登记 D 之前的核心事件。A×16 表示为 A 计算 16 行，A→6602 表示接受编号 6602。最后一列由已经安排且尚未确认的决定重建，{{ auto?'当前最多有两份决定尚待确认。':'当前每次只留一份决定尚待确认。' }}</figcaption>
  </figure>
</template>

<style scoped>
.event { display:grid; grid-template-columns: 8% 22% 48% 22%; align-items:center; gap:0; padding:5px; border-bottom:1px solid var(--edge); }
.event span:last-child { text-align:center; }
@media(max-width:500px) { .event { font-size:12px; padding:4px 0; } .event .mono { font-size:12px; } .controls { display:grid; grid-template-columns:1fr 1fr; } .controls span {display:none;} }
</style>
