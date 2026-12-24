<script setup>
import { computed, ref } from 'vue'
import cpu from '../../../../../examples/inference-systems/results/recovery/costs.json'
import gpu from '../../../../../examples/inference-systems/results/recovery/gpu/costs.json'
import './trace.css'

const useGPU = ref(true), count = ref(2), latest = ref(true), byTime = ref(true)
const ends = [16, 32, 48, 64, 80], origins = [0, ...ends]
const frequency = {16: 2, 32: 0, 48: 4, 64: 1, 80: 6}
function median(values) {
  const xs = [...values].sort((a, b) => a - b)
  return (xs[Math.floor(xs.length / 2)] + xs[Math.floor((xs.length - 1) / 2)]) / 2
}
const matrix = computed(() => {
  const records = (useGPU.value ? gpu : cpu).result
  const result = {}
  for (const s of origins) {
    const {save, bytes, to} = records[s]
    result[s] = {
      save: s ? median(save) : 0,
      bytes: s ? Object.values(bytes).reduce((sum, x) => sum + x, 0) : 0,
      to: Object.fromEntries(Object.entries(to).map(([t, times]) => [t, median(times)]))
    }
  }
  return result
})
const budget = computed(() => ends.map(s => matrix.value[s].bytes)
  .sort((a,b) => b-a).slice(0, count.value).reduce((x,y) => x+y, 0))
const best = computed(() => {
  const m = matrix.value
  let answer
  // Five optional checkpoints. Evaluate all subsets, including a cold start.
  for (let mask = 0; mask < (1 << ends.length); ++mask) {
    const saved = ends.filter((s,i) => mask & (1 << i))
    if (saved.reduce((sum,s) => sum + m[s].bytes, 0) > budget.value) continue
    const save = saved.reduce((sum,s) => sum + m[s].save, 0)
    let restore = 0, rowCost = 0
    const from = {}
    for (const t of ends) {
      if (!frequency[t]) continue
      const valid = [0, ...saved.filter(s => s <= t)]
      const nearest = valid.at(-1)
      const s = latest.value ? nearest : valid.reduce((a,b) => m[a].to[t] < m[b].to[t] ? a : b)
      from[t] = s
      rowCost += frequency[t] * (t - nearest)
      restore += frequency[t] * m[s].to[t]
    }
    // Under the row objective only the placement is fixed. The read policy
    // may still choose an earlier start when evaluating its measured time.
    const total = save + restore
    const cost = byTime.value ? total : rowCost
    if (!answer || cost < answer.cost) answer = {saved, from, save, restore, total, cost}
  }
  return answer
})
const short = x => x < 10 ? x.toFixed(2) : x.toFixed(0)
</script>

<template>
  <figure class="restore-fig times">
    <strong>快照位置与实际使用的恢复起点</strong>
    <div class="opts" role="group" aria-label="模型与设备">
      <button :aria-pressed="!useGPU" @click="useGPU=false">0.8B · CPU</button>
      <button :aria-pressed="useGPU" @click="useGPU=true">2B · GPU</button>
    </div>
    <div class="opts" role="group" aria-label="容量预算">
      <button v-for="k in [1,2]" :key="k" :aria-pressed="count===k" @click="count=k">
        {{ k===1 ? '一份' : '两份' }}
      </button>
      <span>{{ budget.toLocaleString('en-US') }} 字节</span>
    </div>
    <div class="opts" role="group" aria-label="放置依据">
      <button :aria-pressed="!byTime" @click="byTime=false">按行数放置</button>
      <button :aria-pressed="byTime" @click="byTime=true">按时间放置</button>
    </div>
    <div class="opts" role="group" aria-label="恢复规则">
      <button :aria-pressed="latest" @click="latest=true">强制最近</button>
      <button :aria-pressed="!latest" @click="latest=false">允许更早</button>
    </div>
    <table aria-label="行是起点，列是目标，单次恢复中位数，毫秒">
      <thead>
        <tr><th scope="col">从＼到</th>
          <th v-for="t in ends" :key="t" scope="col">{{ t }}<br>×{{ frequency[t] }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="s in origins" :key="s">
          <th scope="row" :class="{blue:best.saved.includes(s)}">{{ s }}</th>
          <td v-for="t in ends" :key="t" :class="{teal:best.from[t]===s}"
              :aria-label="s>t ? '不可回退' : matrix[s].to[t].toFixed(3)+' 毫秒'+(best.from[t]===s?'，采用':'')">
            {{ s>t ? '–' : short(matrix[s].to[t]) }}
          </td>
        </tr>
      </tbody>
    </table>
    <div class="legend">行是起点，列是终点和次数。蓝色标出保存位置，绿色标出实际采用的单次耗时（毫秒）。</div>
    <div class="note" aria-live="polite">
      保存在位置 <b>{{ best.saved.join('、') }}</b>，合计 <b>{{ best.total.toFixed(2) }} ms</b>。<br>
      保存 {{ best.save.toFixed(2) }} ms，恢复 {{ best.restore.toFixed(2) }} ms。<br>
      到 64 的请求从 {{ best.from[64] }} 开始，耗时 {{ matrix[best.from[64]].to[64].toFixed(2) }} ms。
    </div>
    <figcaption>0 表示从头计算。32 没有请求，仍可保存快照。按行数放置时先求最少重放行数的方案，再按所选恢复规则计时。表格为便于阅读作了舍入，合计用原始中位数计算。</figcaption>
  </figure>
</template>

<style scoped>
.times table {display:table;width:100%;table-layout:fixed;border-collapse:separate;border-spacing:2px;margin:.8rem 0 .45rem;font-size:.85rem;line-height:1.45}
.times table tr {background:none;border:0}
.times table :is(th,td) {border:0;text-align:center;padding:.35rem 0;border-radius:4px}
.times table :is(th,td):not(.teal):not(.blue) {background:var(--vp-c-bg);color:var(--vp-c-text-2)}
.times table .teal {font-weight:700}
.times table th:first-child {width:18%}
.times .legend {font-size:.83rem}
@media (max-width:420px) {
  .times table {font-size:.73rem}
  .times .opts {font-size:.84rem}
}
</style>
