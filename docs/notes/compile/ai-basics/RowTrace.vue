<script setup>
import { computed, ref } from 'vue'

const inputs = [[-5, -2, -4], [3, 1, 1], [-5, -2, 4]]
const sample = ref(0)
const count = ref(1)
const row = computed(() => inputs[sample.value])
const best = computed(() => Math.max(...row.value.slice(0, count.value)))
const tentative = computed(() => row.value[0] - best.value)
const minus = value => String(value).replace('-', '−')
</script>

<template>
  <figure class="tensor-demo row-trace" aria-label="边读一行，边看第一格的暂算值">
    <div class="choices" role="group" aria-label="选择加完偏置的行">
      <button v-for="(label, r) in ['第 0 行', '第 1 行', '改掉末项']" :key="r"
        type="button" :aria-pressed="sample === r" @click="sample = r">
        {{ label }}
      </button>
    </div>
    <div class="trace">
      <div v-for="(v, j) in row" :key="j" class="term"
        :class="{ active: j < count, top: j < count && v === best }">
        <div class="caption">第 {{ j }} 列</div>
        <div class="numeric">{{ minus(v) }}</div>
        <div class="note">{{ j >= count ? '未读' : v === best ? '目前最大' : '已读' }}</div>
      </div>
    </div>
    <div class="choices" role="group" aria-label="选择已经读了几项">
      <button v-for="n in 3" :key="n" type="button"
        :aria-pressed="count === n" @click="count = n">
        读 {{ n }} 项
      </button>
    </div>
    <div class="readout" role="status" aria-atomic="true">
      <div>程序已经写下的第一格<b class="numeric">0</b></div>
      <div>{{ count < 3 ? '用目前的最大值重算' : '用全行的最大值重算' }}<b class="numeric">{{ minus(row[0]) }} − {{ best < 0 ? '(' + minus(best) + ')' : best }} = {{ minus(tentative) }}</b></div>
      <div class="caption">
        <template v-if="count < 3 && tentative !== 0">已经出现了比行首更大的数。即使不看末项，也知道程序写错了。</template>
        <template v-else-if="count < 3">还剩 {{ 3 - count }} 项。目前相同，后面可能出现更大的数。</template>
        <template v-else-if="tentative === 0">行首就是最大值。这次提前写出的 0 恰好正确。</template>
        <template v-else>第一步写下的 0 需要改成 {{ minus(tentative) }}。</template>
      </div>
    </div>
  </figure>
</template>

<style src="./tensor-demo.css"></style>
<style scoped>
.trace { margin: 16px 0; display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.term { text-align: center; background: var(--vp-c-bg-soft); border-radius: 6px; padding: 8px 0; }
.term .numeric { font-size: 21px; line-height: 1.7; font-weight: 600; }
.term .note { font-size: 13px; }
.term:not(.active) { color: var(--muted); outline: 1px dashed var(--edge); }
.term.active { background: var(--accent-bg); color: var(--accent); }
.term.top { background: var(--ready-bg); color: var(--ready); box-shadow: inset 0 -3px var(--ready); }
.row-trace .choices button { flex: 1; padding: 5px 2px; }
.readout b { display: inline-block; margin-left: .7em; }
.readout .caption { margin-top: 4px; }
</style>
