<script setup>
import { computed, ref } from 'vue'

const scope = ref(1)
const choices = ['一次更新', '一轮 k', '整组归约']

// All three selections contain the update at (i, j, k) = (9, 19, 12).
const regions = computed(() => {
  const j = scope.value === 0 ? 19 : 16
  const columns = scope.value === 0 ? 1 : 8
  const k = scope.value === 2 ? 0 : 12
  const terms = scope.value === 2 ? 32 : 1
  return [
    { name: 'A', row: 9, col: k, height: 1, width: terms },
    { name: 'B', row: k, col: j, height: terms, width: columns },
    { name: 'C', row: 9, col: j, height: 1, width: columns },
  ]
})

function span(start, count) {
  return count === 1 ? start : start + ':' + (start + count)
}
</script>

<template>
  <div class="block-regions">
    <div class="choices" role="group" aria-label="选择要观察的计算范围">
      <button v-for="(choice, index) in choices" :key="choice" type="button"
        :aria-pressed="scope === index" @click="scope = index">
        {{ choice }}
      </button>
    </div>
    <div role="status" aria-atomic="true">
      <div class="matrices">
        <div v-for="m in regions" :key="m.name" class="matrix">
          <div class="extent">{{ m.name === 'C' ? '写' : '读' }} {{ m.name }} · {{ m.width * m.height }} 项</div>
          <div class="grid" aria-hidden="true">
            <div :style="{
              gridColumn: (m.col + 1) + ' / span ' + m.width,
              gridRow: (m.row + 1) + ' / span ' + m.height,
            }"></div>
          </div>
          <div class="coords">[{{ span(m.row, m.height) }},{{ span(m.col, m.width) }}]</div>
        </div>
      </div>
      <div class="explanation">
        <template v-if="scope === 0">只算第 19 列的第 12 项。两个输入各取一个数，更新一个位置。</template>
        <template v-else-if="scope === 1">固定 k = 12，走过第 16 到 23 列。同一个 A 元素参与八次乘法。</template>
        <template v-else>让 k 走完 32 项。B 要读八整列，C 仍只更新这一行里的八个位置。</template>
      </div>
    </div>
  </div>
</template>

<style scoped>
.block-regions {
  margin: 1.3em auto;
  max-width: 580px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: clamp(8px, 2vw, 18px);
  background: var(--vp-c-bg);
  font-size: 14px;
  line-height: 1.55;
}
.choices, .matrices {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: clamp(6px, 1.5vw, 16px);
  text-align: center;
}
button {
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  min-height: 38px;
  font: inherit;
}
button:hover, button[aria-pressed="true"] {
  background: var(--vp-c-brand-soft);
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}
button[aria-pressed="true"] { font-weight: 600; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.matrix { --ink: var(--vp-c-brand-1); }
.matrix:last-child { --ink: var(--vp-c-green-1); }
.extent { margin: 12px 0 5px; color: var(--ink); font-weight: 600; }
.grid {
  display: grid;
  aspect-ratio: 1;
  grid-template: repeat(32, 1fr) / repeat(32, 1fr);
  outline: 1px solid var(--vp-c-divider);
  background-color: var(--vp-c-bg-soft);
  background-image:
    linear-gradient(to right, var(--vp-c-divider) 1px, transparent 1px),
    linear-gradient(to bottom, var(--vp-c-divider) 1px, transparent 1px);
  background-size: 12.5% 12.5%;
}
.grid > div { background: var(--ink); outline: 0.6px solid var(--ink); }
.coords { font: 12px/1.6 var(--vp-font-family-mono); margin-top: 5px; }
.explanation { margin-top: 10px; }
@media (max-width: 420px) {
  .extent, button { font-size: 13px; }
  .coords { font-size: 11px; }
}
</style>
