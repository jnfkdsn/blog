<script setup>
import { computed, ref } from 'vue'
import trace from './choose-frames.json'

const notes = [
  '开始翻译函数，先建一个空的入口 A。',
  '读到 if，给真侧留出 B1。它还没有指令。',
  '给假侧留出 B2。即使源码省略了 else，条件也可能为假。',
  '写下条件跳转。A 已经结束，两个分支都还空着。',
  '在 B1 写下加法指令。将来执行到这里时，和会放进 t0，v1 仍保留原值。',
  '添上 set 指令，执行时才会把 t0 的值写回 v1。两个分支都还有地方写指令。',
  '两侧都能继续。为后面的语句开一个共同的块 B3。',
  '让真侧跳到 B3。终点已经有了，假侧的边还没有接上。',
  '让假侧也跳到 B3。现在只有 B3 还空着。',
  '写入返回指令。四个块都已结束，函数没有遗漏的出口。'
]
const step = ref(0)
const frame = computed(() => trace[step.value])
const modified = computed(() => Object.keys(frame.value).find(k =>
  frame.value[k].length !== trace[step.value - 1]?.[k]?.length))
const closed = code => ['br','ret','jump'].includes(code.at(-1)?.[0])
</script>

<template>
  <figure class="builder">
    <div class="controls">
      <button type="button" @click="step--" :disabled="!step">上一步</button>
      <span>{{ step + 1 }} / {{ trace.length }}</span>
      <button type="button" @click="step++" :disabled="step === trace.length - 1">下一步</button>
    </div>
    <input type="range" v-model.number="step" min="0" :max="trace.length - 1" aria-label="构造步骤">
    <figcaption aria-live="polite">{{ notes[step] }}</figcaption>
    <div class="blocks">
      <div v-for="key in ['A','B1','B2','B3']" :key="key"
        :class="{ changed: key === modified, future: !frame[key] }">
        <template v-if="frame[key]">
          <b>{{ key }}</b><small>{{ closed(frame[key]) ? '已结束' : '可续写' }}</small>
          <div v-for="(ins,i) in frame[key]" :key="i" class="instruction">{{ ins.join(' ') }}</div>
        </template>
        <small v-else>尚未创建</small>
      </div>
    </div>
  </figure>
</template>

<style scoped>
.builder {
  margin: 1.4rem 0; padding: 14px; border-radius: 14px;
  border: 1px solid var(--vp-c-divider); background: var(--vp-c-bg-soft);
}
.controls { display:flex; align-items:center; justify-content:space-between; gap:4px; }
.controls span { font-variant-numeric:tabular-nums; font-size:14px; }
button { border:1px solid var(--vp-c-brand-1); color:var(--vp-c-brand-1);
  padding:6px 14px; border-radius:9px; font-size:14px; font-weight:600; }
button:disabled { opacity:.42; }
input { width:100%; height:32px; accent-color:var(--vp-c-brand-1); cursor:pointer; }
figcaption { min-height:3.4em; font-size:15px; line-height:1.6; }
.blocks { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.blocks > div { min-width:0; min-height:112px; padding:6px 10px;
  border:1px solid var(--vp-c-divider); background:var(--vp-c-bg); border-radius:8px; }
.blocks .changed { border:2px solid var(--vp-c-brand-1); padding:5px 9px; }
.blocks .future { border-style:dashed; background:transparent; }
small { color:var(--vp-c-text-2); margin-left:6px; font-size:12px; }
.instruction { font:14px/1.6 var(--vp-font-family-mono); }
@media(max-width:500px) {
  .builder { padding:9px; }
  figcaption { min-height:5em; }
  .blocks { gap:5px; }
  .blocks > div { min-height:100px; padding:6px; }
  .blocks .changed { padding:5px; }
  .instruction { font-size:12px; white-space:normal; }
}
</style>
