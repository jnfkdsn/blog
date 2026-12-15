<script setup>
import { computed, ref } from 'vue'
import { lr, items, rules } from '../../../../../examples/traditional/first/results/traces.json'
const source = ref('i-i*i')
const at = ref(6)
const steps = computed(() => lr[source.value])
const row = computed(() => steps.value[at.value])
const states = computed(() => row.value[0])
const top = computed(() => states.value[states.value.length - 1])
const action = computed(() => row.value[3])
const rule = computed(() => action.value[0] === 'r' ? rules[Number(action.value.slice(1))] : null)
const after = computed(() => steps.value[at.value+1]?.[0])
const note = computed(() => {
  if (action.value === 'error') return '这里需要一个操作数 i。当前输入无法继续。'
  if (action.value === 'acc') return '接受。栈里已有完整的 E，输入也已结束。'
  if (!rule.value) return '移入 ' + row.value[2][0] + '，压入状态 ' + action.value.slice(1) + '。'
  const [a, rhs] = rule.value
  const n = rhs.length
  const base = states.value[states.value.length-1-n]
  const dest = after.value[after.value.length-1]
  return '按 ' + a + ' → ' + rhs.join(' ') + ' 归约。弹出 ' + n + ' 层，查 GOTO(' + base + ', ' + a + ') = ' + dest + '。输入不动。'
})
function switchTo(s) {
  source.value = s
  at.value = s === 'i-*i' ? 4 : 6
}
</script>

<template>
  <div class="lr" role="group" aria-label="逐步执行 SLR 分析表">
    <div class="buttons">
      <button v-for="(_, s) in lr" :key="s" :aria-pressed="s === source" @click="switchTo(s)">{{ s }}</button>
    </div>
    <div class="stacks">
      <span>符号</span>
      <b v-for="(q,k) in states" :key="'s'+k" :class="{ pop: rule && k >= states.length-rule[1].length }">{{ row[1][k-1] ?? '·' }}</b>
      <span style="grid-column:1">状态</span>
      <b v-for="(q,k) in states" :key="k" :class="{ hot:k === states.length-1 }">{{ q }}</b>
    </div>
    <div class="pending">余下输入　<b class="hot">{{ row[2][0] }}</b> {{ row[2].slice(1).join(' ') }}</div>
    <div class="decision" aria-live="polite">
      <strong>ACTION({{ top }}, {{ row[2][0] }}) = {{ action }}</strong>
      <div>{{ note }}</div>
    </div>
    <div class="buttons">
      <button :disabled="at === 0" @click="at--">上一步</button>
      <button :disabled="!after" @click="at++">下一步</button>
      <button @click="at = 0">从头走</button>
      <span>{{ at+1 }} / {{ steps.length }}</span>
    </div>
    <div class="items">
      <span>状态 {{ top }} 的项目</span>
      <div v-for="item in items[top]" :key="item">{{ item }}</div>
    </div>
  </div>
</template>

<style scoped>
.lr { margin: 24px 0; padding: clamp(10px, 3vw, 20px); border: 1px solid var(--vp-c-divider); border-radius: 14px; font-size: 15px; }
.buttons { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
button { font-size: 14px; padding: 4px 11px; border-radius: 8px; background: var(--vp-c-default-soft); min-height: 36px; }
.buttons span { color: var(--vp-c-text-2); font-size: 13px; margin-left: auto; }
button:hover:not(:disabled) { box-shadow: inset 0 0 0 1px var(--vp-c-brand-1); }
button:disabled { opacity: .5; }
.stacks { display: grid; grid-template-columns: 2.6em repeat(6, minmax(0, 48px)); gap: 4px; align-items: center; margin: 18px 0 10px; }
.lr b,.pending,.items div,.decision strong,.buttons:first-child button { font-family: var(--vp-font-family-mono); }
.lr b { display: inline-block; text-align: center; background: var(--vp-c-default-soft); line-height: 2; border-radius: 5px; }
.lr .hot,button[aria-pressed=true] { background: var(--vp-c-brand-1); color: var(--vp-c-bg); }
.pending b { width: 2em; }
.lr .pop { background: var(--vp-c-brand-soft); box-shadow: inset 0 -2px var(--vp-c-brand-1); }
.decision { padding: 12px 0; line-height: 1.7; min-height: 6.5em; }
.items { margin-top: 16px; padding-top: 8px; border-top: 1px solid var(--vp-c-divider); }
.items span { color: var(--vp-c-text-2); font-size: 13px; }
@media(max-width:410px) { button { padding: 4px 7px; font-size: 13px; } .lr { font-size: 14px; } }
</style>
