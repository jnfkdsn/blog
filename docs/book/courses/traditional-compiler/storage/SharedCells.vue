<script setup>
import { computed, ref } from 'vue'

const start = ref(1)
const step = ref(0)
const initial = [3, 11, 9, 5]
const actions = ['读 a[1]', '写 b[0]', '再读 a[1]']
const memory = computed(() => initial.map((value, k) => step.value && k === start.value ? 7 : value))
const active = computed(() => step.value === 1 ? start.value : 1)
const explanation = computed(() => {
  const k = start.value
  if (step.value === 0) return '先读第 1 号格，old 得到 11。'
  if (step.value === 1) return '第 ' + k + ' 号格　' + initial[k] + ' → 7，old 仍是 11。'
  return memory.value[1] < 11 ? '7 < 11 成立，返回真。' : '11 < 11 不成立，返回假。'
})
</script>

<template>
  <figure class="cells">
    <div class="options" role="group" aria-label="选择 b 的起点">
      <span>b 的起点</span>
      <button v-for="k in [0,1,2]" :key="k" type="button"
        :aria-pressed="start === k" @click="start = k">{{ k }}</button>
    </div>
    <div class="diagram" role="img" :aria-label="'a 从 0 开始，b 从 ' + start +
      ' 开始，各长 2。当前四格为 ' + memory.join('、') + '。'">
      <span class="legend">格号</span>
      <span v-for="(_, i) in initial" :key="i" :class="{ active: active === i }">{{ i }}</span>
      <span class="legend">内容</span>
      <b v-for="(n, i) in memory" :key="i" :class="{ active: active === i, changed: step && start === i }">{{ n }}</b>
      <span class="legend">视图 a</span>
      <span v-for="i in [0,1]" :key="i" class="window" :class="{ active: step !== 1 && i === 1 }"
        :style="{ gridColumn: i + 2, gridRow: 3 }">a[{{ i }}]</span>
      <span class="legend" style="grid-row:4">视图 b</span>
      <span v-for="i in [0,1]" :key="i" class="window" :class="{ active: step === 1 && i === 0 }"
        :style="{ gridColumn: start + i + 2, gridRow: 4 }">b[{{ i }}]</span>
    </div>
    <div class="options" role="group" aria-label="观察读写的时刻">
      <button v-for="(label, i) in actions" :key="i" type="button" :aria-pressed="step === i"
        @click="step = i">{{ label }}</button>
    </div>
    <figcaption aria-live="polite">{{ explanation }}</figcaption>
  </figure>
</template>

<style scoped>
.cells {
  --ink: #08645c;
  --tint: #dcf4eb;
  margin: 1.5rem auto;
  padding: 17px 12px 14px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  border-radius: 14px;
  font-size: 15px;
}
:global(.dark .cells) { --ink: #7ce3d0; --tint: #123c38; }
.options { display: flex; justify-content: center; align-items: center; flex-wrap: wrap; gap: 6px; }
.options span { margin-right: 4px; }
button { padding: 4px 10px; border-radius: 7px; min-width: 38px; border: 1px solid var(--vp-c-divider); background: var(--vp-c-bg); }
button[aria-pressed=true], .diagram .active { color: var(--ink); background: var(--tint); border-color: currentColor; font-weight: 650; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.diagram { display:grid; grid-template-columns: 3.8em repeat(4, minmax(0, 1fr)); gap: 5px; max-width: 435px; margin: 14px auto 18px; text-align: center; }
.diagram > * { border: 1px solid transparent; border-radius: 6px; padding: 3px 0; color: var(--vp-c-text-2); align-content: center; }
.diagram b { font-size: 19px; color: var(--vp-c-text-1); background: var(--vp-c-bg); border-color: var(--vp-c-divider); padding-block: 10px; }
.diagram .changed { text-decoration: underline 2px; text-underline-offset: 4px; }
.window { font-family: var(--vp-font-family-mono); background: var(--vp-c-default-soft); }
.legend { text-align: right; margin-right: 3px; }
figcaption { text-align: center; margin-top: 12px; line-height: 1.65; }
@media (max-width: 450px) {
  .cells { padding-inline: 6px; font-size: 14px; }
  .diagram { gap: 3px; }
  .options { gap: 4px; }
  button { padding: 5px; }
}
</style>
