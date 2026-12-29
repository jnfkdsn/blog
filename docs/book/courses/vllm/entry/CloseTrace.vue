<script setup>
import { ref, computed } from 'vue'
import './entry.css'
import log from '../../../../../examples/vllm/results/entry/stream/core.txt?raw'
const records = log.trim().split('\n').map(line=>JSON.parse(line))
const i = ref(2)
const frames = [
  [113,'确认 25','第一个结果 6602 交给旧请求，决定 26 已经提交。'],
  [116,'提交 27 后','旧请求还在调度器中。两份决定都未确认。'],
  [117,'撤销','调度器移除了旧请求，页池收回两块。此时槽 3 仍登记在旧号下。'],
  [118,'确认 26','本次没有结果要交付。'],
  [121,'安排 28','决定 28 同时携带旧号的清理信息和新号的三项输入。'],
  [123,'更新槽','执行端已使用槽 3 登记新请求。'],
  [124,'确认 27','此时旧工作才得到确认，不向新请求交付任何内容。'],
  [128,'确认 28','新请求的首项为 882，属于新提示的续写。']
]
const row = computed(()=>records.find(r=>r.i===frames[i.value][0]))
const who = id=>id ? (id.endsWith('ba0992ee')?'旧 · ba0992ee':'新 · a919cbd6') : '无'
const pending = computed(()=>records.filter(r=>r.i<=row.value.i && r.i>=106 && r.event==='scheduled' && !records.some(s=>s.event==='confirmed' && s.seq===r.seq && s.i<=row.value.i)).map(r=>r.seq))
</script>

<template>
  <figure class="ve" aria-label="两次同名提交之间的调度状态和槽 3 归属">
    <div class="dim">只沿核心进程的事件序号查看</div>
    <div class="controls">
      <button type="button" v-for="(f,j) in frames" :key="j" :aria-pressed="i===j" @click="i=j">{{ f[0] }}</button>
    </div>
    <div aria-live="polite">
      <b class="focus">{{ frames[i][1] }}</b>
      <div class="pair">
        <div class="box">调度器活动请求<div class="mono label">{{ who(row.active[0]) }}</div></div>
        <div class="box">Runner 槽 3<div class="mono extra">{{ who(Object.keys(row.slots).find(k=>row.slots[k]===3)) }}</div></div>
        <div class="box">空闲块<div><b>{{ row.free }}</b> / 53</div></div>
        <div class="box">待确认<div><b>{{ pending.join('、') || '无' }}</b></div></div>
      </div>
      <div class="dim">{{ frames[i][2] }}</div>
    </div>
    <figcaption>状态取自选中事件之后的记录。待确认列按安排和确认重建，计入正在处理的决定。两次提交共用外部名 cmpl-example-0。</figcaption>
  </figure>
</template>

<style scoped>
.pair { margin:8px 0; }
@media(max-width:450px){ .controls {display:grid;grid-template-columns:repeat(4,1fr);} }
</style>
