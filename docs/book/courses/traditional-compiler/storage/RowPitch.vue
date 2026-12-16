<script setup>
import { computed, ref } from 'vue'

const selected = ref(13)
const transposed = ref(false)
const slots = Array.from({ length: 15 }, (_, index) => {
  const row = Math.floor(index / 5)
  const col = index % 5
  return { index, row, col, value: row * 10 + col, padding: col === 4 }
})
const cell = computed(() => slots[selected.value])
const row = computed(() => transposed.value ? cell.value.col : cell.value.row)
const col = computed(() => transposed.value ? cell.value.row : cell.value.col)
const coordinate = computed(() => (transposed.value ? 'T' : 'A') + '[' + row.value + ', ' + col.value + ']')
</script>

<template>
  <figure class="pitch">
    <div role="group" class="switch" aria-label="行列顺序">
      <button type="button" :aria-pressed="!transposed" @click="transposed = false">原表 A</button>
      <button type="button" :aria-pressed="transposed" @click="transposed = true">转置视图 T</button>
    </div>
    <div class="layout" aria-live="polite">
      <span>形状 {{ transposed ? '(4, 3)' : '(3, 4)' }}</span>
      <span>步长 {{ transposed ? '(1, 5)' : '(5, 1)' }}</span>
    </div>
    <div class="grid" role="group" aria-label="存储顺序固定。上方为格号，下方为内容">
      <template v-for="s in slots" :key="s.index">
        <span v-if="s.padding" class="gap"><small>{{ s.index }}</small>空位</span>
        <button v-else type="button" :aria-pressed="selected === s.index"
          :aria-label="'格号 ' + s.index + '，值 ' + s.value" @click="selected = s.index">
          <small>{{ s.index }}</small>{{ s.value }}
        </button>
      </template>
    </div>
    <p>上方是格号，下方是内容。</p>
    <figcaption aria-live="polite">
      <strong>{{ coordinate }} = {{ cell.value }}</strong>
      <span>格号　{{ row }} × {{ transposed ? 1 : 5 }} + {{ col }} × {{ transposed ? 5 : 1 }} = {{ selected }}</span>
      <span>地址　1000 + 4 × {{ selected }} = {{ 1000 + 4 * selected }}</span>
    </figcaption>
  </figure>
</template>

<style scoped>
.pitch {
  --ink: #06665d;
  --tint: #def5ed;
  margin: 1.5rem auto;
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  text-align: center;
  background: var(--vp-c-bg-soft);
  padding: 16px 10px;
  font-size: 15px;
  font-variant-numeric: tabular-nums;
}
:global(.dark .pitch) { --ink: #7ce3d0; --tint: #123c38; }
.switch,.layout { display: flex; gap: 10px; justify-content:center; flex-wrap:wrap; }
.layout { gap: 4px 18px; margin: 12px 0; }
button,.gap { background:var(--vp-c-bg); border-radius:7px; padding: 4px 12px; border:1px solid var(--vp-c-divider); }
button[aria-pressed=true] { font-weight: 650; color:var(--ink); background:var(--tint); border-color:currentColor; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset:2px; }
.grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:5px; max-width:385px; margin:auto; }
.grid > * { font-size:18px; padding:2px 0 6px; line-height:1.5; }
.grid .gap { font-size:14px; border-style:dashed; background:transparent; color:var(--vp-c-text-2); }
small { display:block; font-size:13px; line-height:24px; color:var(--vp-c-text-2); }
.pitch p { margin: 9px 0; color:var(--vp-c-text-2); line-height:1.55; font-size:14px; }
figcaption { margin:12px auto 0; display:grid; gap:2px; }
strong { color:var(--ink); font-size:17px; }
@media(max-width:430px) {
  .pitch { font-size:14px; padding-inline:6px; }
  .grid { gap:3px; }
}
</style>
