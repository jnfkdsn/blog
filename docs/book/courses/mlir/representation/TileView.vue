<script setup>
import { ref, computed } from 'vue'

// The same matrices as seed=1 in ir-construction/unit.py.
const a = Array.from({ length: 12 }, (_, i) => i - 3)
const b = Array.from({ length: 20 }, (_, i) => (3 * i - 1 + 11) % 11 - 5)
const dot = (row, col) => [0, 1, 2, 3].reduce(
  (sum, k) => sum + a[row * 4 + k] * b[k * 5 + col], 5)
const tiles = [[0, 0, 2, 3], [0, 3, 2, 2], [2, 0, 1, 3], [2, 3, 1, 2]]
const selected = ref(3)
const tile = computed(() => tiles[selected.value])
const overlaps = (i, axis) => i >= tile.value[axis] && i < tile.value[axis] + tile.value[axis + 2]
const first = computed(() => dot(tile.value[0], tile.value[1]))
const inputViews = [{ name: 'A', cols: 4, data: a }, { name: 'B', cols: 5, data: b }]
</script>

<template>
  <figure class="tiles" aria-label="选择一块输出，追溯矩阵乘加所需的行与列">
    <div class="sources">
      <div v-for="({name, cols, data}, side) in inputViews" :key="name">
        <b>{{ name }} <span>{{ data.length / cols }} × {{ cols }}</span></b>
        <div class="source" :style="{gridTemplateColumns:'repeat('+cols+',1fr)'}">
          <span v-for="(v, i) in data" :key="i"
            :class="{lit:overlaps(side ? i % cols : Math.floor(i / cols), side)}">{{ v }}</span>
        </div>
      </div>
    </div>
    <div class="target">
      <div>
        <b>Y <span>3 × 5　选择输出块</span></b>
        <div class="matrix" role="group" aria-label="输出 Y，行列从零开始">
          <button v-for="([row, col, m, n], i) in tiles" :key="i"
            type="button" :aria-pressed="selected === i"
            :aria-label="'起点 (' + row + ', ' + col + ')，' + m + ' 行 ' + n + ' 列'"
            :style="{gridArea:(row+1)+' / '+(col+1)+' / span '+m+' / span '+n,
                     gridTemplateColumns:'repeat('+n+',1fr)'}" @click="selected=i">
            <span v-for="cell in m*n" :key="cell">{{
              2 * dot(row + Math.floor((cell - 1) / n), col + (cell - 1) % n)
            }}</span>
          </button>
        </div>
      </div>
      <figcaption aria-live="polite">
        <strong>从 ({{ tile[0] }}, {{ tile[1] }}) 开始</strong>
        <div>{{ tile[2] }}×4 乘 4×{{ tile[3] }}，得到 {{ tile[2] }}×{{ tile[3] }} 块</div>
        <div>块内左上角的元素</div>
        <div class="value">P = {{ first }}，Y = {{ first * 2 }}</div>
      </figcaption>
    </div>
  </figure>
</template>

<style scoped>
.tiles {margin:1.5rem 0;padding:clamp(10px,2.6vw,22px);border:1px solid var(--vp-c-divider);border-radius:14px;font-size:14px;line-height:1.55;font-variant-numeric:tabular-nums;container-type:inline-size}
.sources {margin:auto;display:grid;grid-template-columns:4fr 5fr;gap:clamp(10px,4%,24px);max-width:475px}
b {display:block;font-size:16px;margin-bottom:6px}
b span {color:var(--vp-c-text-2);font-size:13px;font-weight:500}
.source {display:grid;gap:3px}
.source span {display:grid;place-items:center;border-radius:4px;height:clamp(24px,7cqw,32px);color:var(--vp-c-text-2);background:var(--vp-c-bg-soft)}
.source .lit {font-weight:650;color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft);box-shadow:inset 0 0 0 1px currentColor}
.target {display:flex;align-items:center;justify-content:space-evenly;gap:16px;flex-wrap:wrap;margin-top:16px;padding-top:12px;border-top:1px solid var(--vp-c-divider)}
.target>div {width:min(100%,237px)}
.matrix {display:grid;grid-template-columns:repeat(5,1fr);grid-template-rows:repeat(3,36px);gap:5px}
.matrix button {display:grid;place-items:center;padding:0;border-radius:6px;border:1px solid var(--vp-c-divider);color:var(--vp-c-text-1);background:var(--vp-c-bg-soft);cursor:pointer;font:inherit}
.matrix button:hover,.matrix button:focus-visible {outline:2px solid var(--vp-c-brand-1);outline-offset:1px}
.matrix button[aria-pressed=true] {background:#414ab5;color:white;font-weight:650}
figcaption {line-height:1.85;min-width:170px}
.value {font-weight:650;color:var(--vp-c-brand-1)}
@container (max-width:425px) {figcaption {text-align:center}.target{gap:10px}.source span{font-size:13px}}
</style>
