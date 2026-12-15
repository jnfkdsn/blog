<script setup>
import { computed, ref } from 'vue'
import { scans } from '../../../../../examples/traditional/first/results/traces.json'
const input = ref('abb')
const at = ref(3)
const rows = computed(() => scans[input.value])
const row = computed(() => rows.value[at.value])
const pos = computed(() => row.value[0])
const best = computed(() => row.value[2])
const end = computed(() => best.value?.[0] ?? 0)
const done = computed(() => at.value === rows.value.length - 1)
function choose(s) {
  input.value = s
  at.value = 0
}
</script>

<template>
  <div class="scan" role="group" aria-label="逐字符扫描第一个记号">
    <div class="controls">
      <button v-for="(_, s) in scans" :key="s" :aria-pressed="s === input" @click="choose(s)">{{ s }}</button>
    </div>
    <div class="strip" aria-hidden="true">
      <div v-for="(letter, k) in input" :key="k" class="cell"
           :class="{ accepted:k < end, tentative:k >= end && k < pos && !done }">
        {{ letter }}
        <small>{{ k }}</small>
        <span v-if="k === (done ? end : pos)" class="cursor">▾</span>
      </div>
      <div class="cell eof">末尾<small>{{ input.length }}</small>
        <span v-if="input.length === (done ? end : pos)" class="cursor">▾</span>
      </div>
    </div>
    <div class="readout" aria-live="polite">
      <div>已读到偏移 <b>{{ pos }}</b>　最近接受 <b>{{ best ? best[1] + ' [0, ' + end + ')' : '暂无' }}</b></div>
      <div v-if="done">交出 <b>{{ input.slice(0, end) }}</b>。{{ input.slice(end) ? '下一次从偏移 ' + end + ' 读 ' + input.slice(end) + '。' : '已经读完。' }}</div>
      <div v-else-if="pos === 0">从偏移 0 开始，箭头指向下一个字符。</div>
      <div v-else-if="pos > end">虚线标出的部分还在试读。{{ pos === input.length ? '到达末尾，只能退回上次接受处。' : '再读一个字符，看能否接受更长的一段。' }}</div>
      <div v-else>当前前缀可以成词，{{ pos === input.length ? '已到文件末尾。' : '还要检查是否能继续。' }}</div>
    </div>
    <div class="controls">
      <button :disabled="at === 0" @click="at--">上一步</button>
      <button :disabled="done" @click="at++">{{ at >= rows.length-2 ? '交出记号' : '读一个字符' }}</button>
      <button @click="at = 0">重来</button>
    </div>
  </div>
</template>

<style scoped>
.scan { border: 1px solid var(--vp-c-divider); border-radius: 14px; margin: 22px 0; padding: clamp(10px, 3vw, 20px); font-size: 15px; }
.controls,.strip { display: flex; gap: 6px; flex-wrap: wrap; }
button { padding: 4px 11px; font-size: 14px; border-radius: 8px; background: var(--vp-c-default-soft); min-height: 36px; }
button[aria-pressed=true],.accepted { background: var(--vp-c-brand-1); color: var(--vp-c-bg); }
button:hover:not(:disabled) { box-shadow: inset 0 0 0 1px var(--vp-c-brand-1); }
button:disabled { opacity: .5; }
.strip { margin: 36px 0 29px; justify-content: center; gap: 0; font: 600 19px/2.2 var(--vp-font-family-mono); }
.cell { width: min(16vw, 64px); text-align: center; border: 1px solid var(--vp-c-divider); position: relative; }
.cell small,.cursor { position: absolute; left: 0; transform: translateX(-50%); top: 100%; color: var(--vp-c-text-2); font: 13px/1.7 var(--vp-font-family-mono); }
.cursor { top: -25px; color: var(--vp-c-brand-1); font-size: 22px; line-height: 1; }
.eof { border-style: dashed; font: 14px/3 var(--vp-font-family-base); }
.tentative { background: var(--vp-c-brand-soft); border-bottom: 2px dashed var(--vp-c-brand-1); }
.readout { margin: 12px 0; line-height: 1.7; min-height: 5.1em; }
@media(max-width: 410px) { button { padding: 4px 7px; font-size: 13px; } }
</style>
