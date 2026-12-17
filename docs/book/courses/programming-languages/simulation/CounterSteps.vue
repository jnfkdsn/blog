<script setup>
import { computed, ref } from 'vue'
import traces from '../../../../../examples/programming-languages/semantics/results/simulation.json'

const modes = { normal: '正常执行', stale: '漏掉清零', spin: '合并处空转' }
const labels = { ready: '等待请求', merge: '待合并', clear: '待清零' }
const actions = { start: '初态', merge: '合并', clear: '清零', read: '读取' }
const mode = ref('normal')
const i = ref(0)
const rows = computed(() => traces[mode.value][0])
const row = computed(() => rows.value[i.value])
const last = computed(() => i.value === rows.value.length - 1)
const differs = computed(() => row.value.out_s[0] !== row.value.out_t[0])
const action = computed(() => {
  const a = row.value.action
  if (a === 'clear' && mode.value === 'stale') return '跳过清零'
  if (a === 'merge' && mode.value === 'spin') return '空转'
  return actions[a] || a
})
const note = computed(() => {
  const r = row.value
  if (differs.value) return '本步发出两个不同的读数。调用者现在也能看出差别。'
  if (!r.relation) return '恢复接收请求时，旧增量仍在。状态关系已经失效，尚未发出读数。'
  if (!r.progress) return '这一步又回到了原状态。数值关系仍成立，但永远无法处理下一次读取。'
  if (r.phase === 'clear') return '基数已经包含增量。在清零之前，只有基数代表计数。'
  if (r.phase === 'merge') return '增量达到阈值。B 已经接收这次加法，接下来只做内部工作。'
  if (r.action === 'clear') return '增量已归零。现在又能用两格之和读取计数。'
  if (r.action === 'read') return '两边都发出 15。已完成全部请求。'
  return i.value ? '增量未达到阈值，两边都可以直接接收下一条请求。' : '初值为 10。依次发出 add(3)、add(2)、read()。'
})
function select(key) {
  i.value = 0
  mode.value = key
}
</script>

<template>
  <figure class="counter-steps" aria-label="两个计数器的逐步模拟">
    <div class="modes" role="group" aria-label="实现 B 的运行方式">
      <button v-for="(name, key) in modes" :key="key" :aria-pressed="key === mode"
              type="button" @click="select(key)">{{ name }}</button>
    </div>
    <div class="control">
      <button type="button" :disabled="!i" @click="i--">上一步</button>
      <span>{{ i }} / {{ rows.length - 1 }}　{{ action }}</span>
      <button type="button" :disabled="last" @click="i++">下一步</button>
    </div>
    <div aria-live="polite" aria-atomic="true">
      <div class="pair">
        <div>
          <b>A · 总数</b>
          <span>已接收 {{ row.pc_s }} 条</span>
          <strong>n = {{ row.n }}</strong>
          <span>{{ i ? '本次匹配 ' + row.steps + ' 步' : '尚未执行' }}</span>
          <span>读数 {{ row.out_s[0] ?? '—' }}</span>
        </div>
        <div>
          <b>B · {{ labels[row.phase] }}</b>
          <span>已接收 {{ row.pc_t }} 条</span>
          <strong>b = {{ row.base }}<br>d = {{ row.delta }}</strong>
          <span>读数 {{ row.out_t[0] ?? '—' }}</span>
        </div>
      </div>
      <div class="result" :class="{error: !row.relation || differs || !row.progress}">
        <b>{{ row.n }} {{ row.relation ? '=' : '≠' }} {{ row.base }}{{ row.phase === 'clear' ? '' : ' + ' + row.delta }}</b>
        <span>{{ row.relation ? '状态相关' : '关系失效' }} · 秩 {{ row.rank }}{{ !row.progress ? '（未下降）' : '' }}</span>
      </div>
      <figcaption>{{ note }}</figcaption>
    </div>
    <button type="button" :disabled="!i" class="reset" @click="i = 0">回到初态</button>
  </figure>
</template>

<style scoped>
.counter-steps { margin: 1.6rem 0; padding: 1rem; border: 1px solid var(--vp-c-divider); border-radius: 14px; font-size: .92rem; font-variant-numeric: tabular-nums; line-height: 1.6; }
.modes, .control, .result { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .4rem; }
.counter-steps button { font: inherit; color: var(--vp-c-brand-1); padding: .38rem .62rem; border-radius: 7px; background: var(--vp-c-default-soft); min-height: 40px; }
.modes button { flex: auto; }
.counter-steps button[aria-pressed=true] { background: var(--vp-button-brand-bg); color: var(--vp-button-brand-text); }
.counter-steps button:disabled { opacity: .45; cursor: default; }
.counter-steps button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.control { margin: .8rem 0; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: .65rem; }
.pair > div { display: grid; gap: .22rem; padding: .7rem 1rem; background: var(--vp-c-bg-soft); border-radius: 10px; }
.pair span { color: var(--vp-c-text-2); }
.pair strong { font: 600 1.05rem/1.55 var(--vp-font-family-mono); }
.result { margin: .9rem 0 .55rem; color: var(--vp-c-brand-1); }
.result.error { color: var(--vp-c-danger-1); }
.counter-steps figcaption { color: var(--vp-c-text-1); text-align: left; line-height: 1.7; min-height: 3.4em; }
.counter-steps .reset { display: block; margin: .4rem auto 0; background: transparent; }
@media (max-width: 510px) {
  .counter-steps { font-size: .84rem; padding: .75rem; }
  .counter-steps button { padding: .35rem .45rem; }
  .pair > div { padding: .6rem; }
  .counter-steps figcaption { min-height: 5.1em; }
}
</style>
