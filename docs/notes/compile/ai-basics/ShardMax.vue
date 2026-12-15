<script setup>
import { computed, ref } from 'vue'

const splitCols = ref(true)
const merged = ref(false)
const t = [[-5, -2, -4, 1], [3, 1, 1, -4]]
const maxima = t.map(row => Math.max(...row))
const device = (i, j) => splitCols.value ? Math.floor(j/2) : i
const local = (i, j) => splitCols.value
  ? Math.max(...t[i].slice(2 * device(i,j), 2 * device(i,j) + 2)) : maxima[i]
const subtract = (i, j) => merged.value ? maxima[i] : local(i, j)
const mismatch = (i, j) => subtract(i,j) !== maxima[i]
const errors = computed(() => t.flatMap((row, i) => row.filter((_, j) => mismatch(i,j))).length)
const number = n => String(n).replace('-', '−')
const localSummary = d => splitCols.value
  ? t.map((_, i) => number(local(i, 2*d))).join('，') : number(maxima[d])
</script>

<template>
  <figure class="tensor-demo shard-max" aria-label="按行或按列分给设备，比较减法结果">
    <div class="choices" role="group" aria-label="分片方向">
      <button type="button" :aria-pressed="!splitCols" @click="splitCols = false">按行切分</button>
      <button type="button" :aria-pressed="splitCols" @click="splitCols = true">按列切分</button>
    </div>
    <div class="caption">加完偏置的 T，角标为设备号</div>
    <div class="matrix" :class="{ vertical: splitCols }">
      <template v-for="(row,i) in t" :key="i">
        <div v-for="(v,j) in row" :key="j" class="cell" :class="'device-' + device(i,j)">
          <span class="numeric">{{ number(v) }}</span>
          <span class="tag">{{ device(i,j) }}</span>
        </div>
      </template>
    </div>
    <div class="local-max">
      <div v-for="d in [0,1]" :key="d" :class="'device-' + d">
        设备 {{ d }} 局部最大值
        <strong>{{ localSummary(d) }}</strong>
      </div>
    </div>
    <div v-if="splitCols" class="choices" role="group" aria-label="减法之前">
      <button type="button" :aria-pressed="!merged" @click="merged = false">各用本地值</button>
      <button type="button" :aria-pressed="merged" @click="merged = true">先合并最大值</button>
    </div>
    <div v-else class="by-row">一行只有一位持有者，无需跨设备合并。</div>
    <div class="caption">各格相减后的结果</div>
    <div class="matrix" :class="{ vertical: splitCols }">
      <template v-for="(row,i) in t" :key="i">
        <div v-for="(v,j) in row" :key="j" class="cell"
          :class="['device-' + device(i,j), { wrong: mismatch(i,j) }]">
          <span class="numeric">{{ number(v - subtract(i,j)) }}</span>
          <span v-if="mismatch(i,j)" class="tag">错</span>
        </div>
      </template>
    </div>
    <div class="readout" aria-atomic="true" role="status">
      <template v-if="errors">
        有 <strong>{{ errors }} 格</strong>减错了。第 0 行左半减了 −2，右半减了 1。第 1 行也用了两个不同的最大值。
      </template>
      <template v-else>
        {{ splitCols ? '两台设备都拿到 [1, 3]。' : '设备 0 只用 1，设备 1 只用 3。' }}
        每行的四个数都减去该行的最大值，八格都正确。
      </template>
    </div>
  </figure>
</template>

<style src="./tensor-demo.css"></style>
<style scoped>
.shard-max button { flex: 1; padding: 6px 2px; }
.matrix { display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px 4px; }
.matrix.vertical { gap: 4px; }
.vertical .cell:nth-child(4n+2) { margin-right: 3px; }
.vertical .cell:nth-child(4n+3) { margin-left: 3px; }
.cell { position: relative; text-align: center; border-radius: 5px; padding: 9px 0; }
.numeric { font-size: 18px; font-weight: 600; }
.tag { font-size: 12px; position: absolute; top: 0; right: 4px; }
.device-0 { background: var(--accent-bg); color: var(--accent); }
.device-1 { background: var(--ready-bg); color: var(--ready); }
.wrong { box-shadow: inset 0 -3px var(--vp-c-danger-1); }
.wrong .tag { color: var(--vp-c-danger-1); font-weight: 600; }
.caption { margin: 12px 0 5px; }
.local-max { margin: 12px 0; display: grid; grid-template-columns: repeat(2, 1fr); text-align: center; gap: 6px; }
.local-max > div { border-radius: 5px; font-size: 13px; padding: 5px 0; }
.local-max strong { display: block; color: inherit; font-size: 16px; }
.by-row { text-align: center; padding: 8px 0; }
@media (max-width: 375px) {
  .tag { right: 2px; font-size: 11px; }
  .cell { padding: 12px 0 6px; }
}
</style>
