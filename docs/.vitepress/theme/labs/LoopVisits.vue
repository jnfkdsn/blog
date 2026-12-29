<script setup>
import { computed, ref } from 'vue'
import sample from '../../../../examples/traditional/workshop/graphs/count.json'

// In this specific program each successful test of x is followed immediately
// by outside(x). The last, unsuccessful comparison reads the returned x.
const choice = ref(2)
const step = ref(0)
const test = computed(() => sample.tests[choice.value])
const readings = computed(() => [...test.value.calls, test.value.result])
const x = computed(() => readings.value[step.value])
const more = computed(() => step.value < test.value.calls.length)
function select(i) {
  choice.value = i
  step.value = 0
}
</script>

<template>
  <figure class="visits" aria-label="count 的循环头读取记录">
    <div class="controls" role="group" aria-label="选择形参 x">
      <span>传入 x</span>
      <button v-for="(row, i) in sample.tests" :key="i"
              :aria-pressed="i === choice" @click="select(i)">{{ row.args[1] }}</button>
    </div>
    <div class="inputs">
      <div :class="{ selected: !step }"><b>start → head</b>调用时传入的 x</div>
      <div :class="{ selected: step }"><b>body → head</b>上次减一的结果</div>
    </div>
    <div aria-live="polite" aria-atomic="true" class="status">
      <strong>第 {{ step + 1 }} 次到达 head</strong>
      <div>{{ step ? '从 body 返回' : '从 start 进入' }}，读到 x = {{ x }}。</div>
      <div v-if="more">0 &lt; {{ x }} 成立，接着记录 {{ x }}，把 x 改成 {{ x - 1 }}。</div>
      <div v-else>条件为假，转到 exit 返回 {{ x }}。这次不调用 outside。</div>
      <div class="events">此前的调用　[{{ test.calls.slice(0, step).join(', ') }}]</div>
    </div>
    <div class="controls">
      <button :disabled="!step" @click="step--">上一次</button>
      <button :disabled="!more" @click="step++">下一次到达</button>
      <span>{{ step + 1 }} / {{ readings.length }}</span>
    </div>
    <figcaption>按 count.json 的四组观测回看。高亮的一侧是本次实际经过的边。</figcaption>
  </figure>
</template>

<style scoped>
.visits { margin: 1.3rem 0; padding: 16px; border-radius: 14px; border: 1px solid var(--vp-c-divider); font-size: 14px; line-height: 1.8 }
.inputs { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 16px }
.inputs div { border: 1px solid var(--vp-c-divider); background: var(--vp-c-bg-soft); border-radius: 8px; padding: 10px }
.inputs b { display: block; font-family: var(--vp-font-family-mono) }
.inputs .selected, button[aria-pressed=true] { color: var(--vp-c-brand-1); border-color: currentColor; background: var(--vp-c-brand-soft) }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center }
button { min-width: 36px; padding: 4px 9px; border: 1px solid var(--vp-c-divider); font-weight: 600; border-radius: 7px }
button:disabled { opacity: .5; cursor: default }
button:enabled:hover { background: var(--vp-c-brand-soft) }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px }
.status { margin: 14px 0 }
.events, figcaption { color: var(--vp-c-text-2) }
figcaption { font-size: 13px; margin-top: 12px }
@media (max-width: 480px) { .inputs { grid-template-columns: 1fr } .inputs div { padding: 6px 8px } }
</style>
