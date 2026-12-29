<script setup>
import { ref } from 'vue'
import './entry.css'
const stage = ref(0)
const names = ['提交', '执行', '返回']
const areas = [
  ['前端', 'LLMEngine', '输入与交付状态'],
  ['核心', 'EngineCore', '请求进度与页分配'],
  ['执行端', 'Executor → Worker → Runner', '输入张量与 KV Cache']
]
const path = [
  [[0, '登记结果的接收者'], [1, '接纳请求，等待调度']],
  [[1, '选择位置并分配页'], [2, '在设备上运行模型并采样']],
  [[2, '交回采样结果'], [1, '确认新编号，判断是否结束'], [0, '反分词，按要求交付']]
]
const notes = [
  '提交只需要一次。前端可以同时保留许多请求的交付状态。',
  '提交与返回之间可以重复多轮执行。输入从 16 行变为 1 行时，设备仍保留先前的历史。',
  '本轮只选出 6602。核心还要安排下一轮，离线调用者此时没有拿到最终结果。'
]
</script>

<template>
  <figure class="ve" aria-label="沿一次请求查看三处状态与消息方向">
    <div class="controls">
      <button v-for="(name,i) in names" :key="name" type="button" :aria-pressed="stage===i" @click="stage=i">{{ i+1 }}　{{ name }}</button>
    </div>
    <div class="stack" aria-live="polite">
      <div v-for="(area,i) in areas" :key="area[0]" class="box node" :class="{tint:path[stage].some(p=>p[0]===i)}">
        <div><b>{{ area[0] }}</b>　<span class="mono">{{ area[1] }}</span><div class="dim">{{ area[2] }}</div></div>
        <div v-for="item in path[stage].filter(p=>p[0]===i)" :key="item[0]"><b>{{ path[stage].indexOf(item)+1 }}.</b> {{ item[1] }}</div>
      </div>
      <div v-for="(name,i) in ['EngineCoreRequest','SchedulerOutput']" :key="name" class="link mono" :class="stage===i || stage===2 ? 'label':'dim'" :style="{gridRow:2*i+2}">
        {{ stage===2 ? ['↑ EngineCoreOutputs','↑ ModelRunnerOutput'][i] : '↓ '+name }}
      </div>
    </div>
    <figcaption>{{ notes[stage] }}</figcaption>
  </figure>
</template>

<style scoped>
.stack { display: grid; grid-template-rows: auto auto auto auto auto; grid-template-columns: minmax(0,1fr); gap: 5px; }
.node { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; column-gap:10px; }
.link { text-align:center; grid-column:1; }
</style>
