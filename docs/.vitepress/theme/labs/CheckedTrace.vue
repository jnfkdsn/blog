<script setup lang="ts">
import { computed, ref } from 'vue'

const max = 2147483647
const flag = ref(true)
const x = ref(max)
const logged = ref(true)
const trace = computed(() => {
  const entered = flag.value
  const record = entered && logged.value
  const arg = entered && !logged.value ? Math.min(31, x.value) : x.value
  const failed = arg === max
  const events = [3]
  if (record) events.push(x.value)
  if (!failed) events.push(arg + 1)
  return {
    failed, events, arg,
    owner: entered ? 'lift' : 'step',
    second: !entered ? '假分支，跳过 lift' : record ? 'lift 记录实参 ' + x.value : 'lift 将上限设为 31',
    last: failed ? '未执行末尾的 outside' : 'step 记录返回值 ' + (arg + 1),
  }
})
</script>

<template>
  <figure class="ws-trace">
    <div class="choices">
      <div role="group" aria-label="辅助函数的实现">
        <b>lift</b>
        <button v-for="v in [false, true]" :key="String(v)" type="button" @click="logged = v"
          :aria-pressed="v === logged">{{ v ? '先记录实参' : '限制上界' }}</button>
      </div>
      <div role="group" aria-label="条件 c">
        <b>c</b>
        <button v-for="v in [true, false]" :key="String(v)" type="button" @click="flag = v"
          :aria-pressed="v === flag">{{ String(v) }}</button>
      </div>
      <div role="group" aria-label="传入整数 x">
        <b>x</b>
        <button v-for="v in [max, max - 1]" :key="v" type="button" @click="x = v"
          :aria-pressed="v === x">{{ v }}</button>
      </div>
    </div>
    <div class="trace" aria-live="polite" aria-atomic="true">
      <div class="step">step 记录 3</div>
      <div class="step">{{ trace.second }}</div>
      <div class="step" :class="{ failure: trace.failed }">
        {{ trace.owner }} 内的 {{ trace.arg }} + 1
        <strong>{{ trace.failed ? '溢出' : '= ' + (trace.arg + 1) }}</strong>
      </div>
      <div class="step" :class="{ skipped: trace.failed }">{{ trace.last }}</div>
      <div class="observed">
        <div>事件 <b>[{{ trace.events.join(', ') }}]</b></div>
        <div>状态 <b>{{ trace.failed ? '1 · 溢出' : '0 · 正常' }}</b></div>
        <div>结果槽 <b>{{ trace.failed ? '保留 503' : '写入 ' + (trace.arg + 1) }}</b></div>
      </div>
    </div>
    <figcaption>先选「先记录实参」、true 和最大整数，再换成 false 和小一的整数。第二个事件的值相同，发出它的函数却变了。</figcaption>
  </figure>
</template>

<style scoped>
.ws-trace { margin: 24px 0; padding: 16px; border-radius: 12px; border: 1px solid var(--vp-c-divider); background: var(--vp-c-bg-soft); font-size: 14px; line-height: 1.65; }
.choices, [role=group], .observed { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.choices { gap: 8px 22px; }
button { border: 1px solid var(--vp-c-divider); border-radius: 7px; background: var(--vp-c-bg); padding: 4px 9px; }
button[aria-pressed=true] { background: var(--vp-c-brand-3); color: white; border-color: transparent; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.trace { font-variant-numeric: tabular-nums; margin-top: 15px; border-radius: 8px; padding: 13px; background: var(--vp-c-bg); }
.step { padding: 4px 0 4px 13px; border-left: 3px solid var(--vp-c-brand-2); }
.failure { border-color: var(--vp-c-danger-1); color: var(--vp-c-danger-1); }
.skipped { border-color: var(--vp-c-divider); color: var(--vp-c-text-2); }
.observed { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--vp-c-divider); gap: 4px 19px; }
.observed b { display: inline-block; }
figcaption { margin-top: 10px; color: var(--vp-c-text-2); }
</style>
