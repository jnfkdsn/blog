<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'

const places = [
  {
    title: 'H 测试前', actual: [0, 4, 8, 12], least: [0, 13], upper: [0, Infinity],
    focus: 9, note: '9 从最小覆盖这一行就出现了。它在 8 和 12 之间，任何覆盖这两点的单区间都得容纳它。'
  },
  {
    title: 'B 加四前', actual: [0, 4, 8], least: [0, 9], upper: [0, 9],
    focus: 9, note: '9 到 MFP 才出现。把 H 的整格交给测试就会放行 9，分开测试各轮的单点则不会。拓宽也没法让 10 通过这次测试。'
  },
  {
    title: 'R 读取前', actual: [12], least: [10, 13], upper: [10, Infinity],
    focus: 13, note: '13 来自 B 允许的 9。10 和 11 在 H 合流时已经被区间包含，三者都能通过假边。只有 13 和更大的数会越界。'
  }
]
const selected = ref(1)
const point = computed(() => places[selected.value])
const rows = computed(() => {
  const { actual, least, upper } = point.value
  const cover = [actual[0], actual[actual.length - 1]]
  const interval = (label: string, [lo, hi]: number[]) => ({
    label, text: '[' + lo + ', ' + (hi === Infinity ? '+∞' : hi) + ']',
    contains: (n: number) => lo <= n && n <= hi
  })
  return [
    { label: '真实到达 C', text: '{' + actual.join(', ') + '}', contains: (n: number) => actual.includes(n) },
    interval('最小覆盖 α(C)', cover), interval('逐路径 MOP', cover),
    interval('逐点合流 MFP', least), interval('立即拓宽 U', upper)
  ]
})
</script>

<template>
  <StudyFigure label="同一个整数从哪一行开始被允许">
    <div class="controls" role="group" aria-label="程序点">
      <button v-for="(p, i) in places" :key="p.title" :aria-pressed="selected === i"
        @click="selected = i">{{ p.title }}</button>
    </div>
    <div class="sheet">
      <div class="axis" aria-hidden="true">
        <span v-for="n in 15" :key="n" :class="{focus: n-1 === point.focus}">{{ n === 15 ? '…' : n-1 }}</span>
      </div>
      <div v-for="(row, i) in rows" :key="row.label" class="layer">
        <div class="name"><b>{{ row.label }}</b><span>{{ row.text }}</span></div>
        <div class="axis" aria-hidden="true">
          <span v-for="n in 15" :key="n" :class="{focus: n-1 === point.focus, included: row.contains(n-1)}">
            {{ !row.contains(n-1) ? '·' : n === 15 ? '→' : i && !rows[i-1].contains(n-1) ? '＋' : '●' }}
          </span>
        </div>
      </div>
    </div>
    <div class="hint">● 已有　＋ 本行新增　→ 无上界</div>
    <div class="explain" aria-live="polite"><b class="value">{{ point.title }}</b>　{{ point.note }}</div>
  </StudyFigure>
</template>

<style scoped>
.axis {display:grid;grid-template-columns:repeat(15,1fr);text-align:center;font-size:13px;color:var(--muted)}
.layer {margin-top:8px}
.name {display:flex;justify-content:space-between;align-items:baseline;gap:4px;flex-wrap:wrap;margin-bottom:3px}
.name span {font-variant-numeric:tabular-nums;font-size:14px}
.layer .axis {font-size:14px}
.included {color:var(--ink);background:var(--wash);font-weight:700}
.axis .focus {color:var(--accent);outline:1.5px solid currentColor;border-radius:3px;font-weight:700}
.explain {margin-top:9px}
@media(max-width:420px) { .axis {font-size:12px} .name span {font-size:13px} }
</style>
