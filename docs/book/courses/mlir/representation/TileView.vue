<script setup>
import { ref, computed } from 'vue'
const tiles = [
  [0, 0, 2, 3], [0, 3, 2, 2], [2, 0, 1, 3], [2, 3, 1, 2]
]
const selected = ref(0)
const tile = computed(() => tiles[selected.value])
</script>

<template>
  <figure class="tiles" aria-label="按输出块查看输入的切片">
    <div class="output">
      <div class="matrix" role="group" aria-label="选择 Y 的一个块，行列从零开始">
        <button v-for="([row, col, m, n], i) in tiles" :key="i"
          type="button" :aria-pressed="selected === i"
          :aria-label="'起点 (' + row + ', ' + col + ')，' + m + ' 行 ' + n + ' 列'"
          :style="{ gridArea: (row+1)+' / '+(col+1)+' / span '+m+' / span '+n }" @click="selected=i">
          <span class="cells" :style="{gridTemplateColumns:'repeat('+n+', 1fr)', gridTemplateRows:'repeat('+m+', 1fr)'}">
            <i v-for="cell in m*n" :key="cell"></i>
          </span>
        </button>
      </div>
      <small>输出 Y　3 × 5</small>
    </div>
    <figcaption aria-live="polite">
      <strong>从 ({{ tile[0] }}, {{ tile[1] }}) 开始</strong>
      <div>A 取 {{ tile[2] }} 行，B 取 {{ tile[3] }} 列</div>
      <div class="shapes">{{ tile[2] }}×4 · 4×{{ tile[3] }} → {{ tile[2] }}×{{ tile[3] }}</div>
      <small>行列从 0 开始，内积长度仍为 4</small>
    </figcaption>
  </figure>
</template>

<style scoped>
.tiles {margin:1.4rem 0;padding:18px 12px;display:flex;align-items:center;justify-content:space-evenly;gap:15px;flex-wrap:wrap;border:1px solid var(--vp-c-divider);border-radius:14px}
.output{text-align:center;display:grid;gap:7px;width:min(100%,234px)}
.matrix{display:grid;grid-template-columns:repeat(5,1fr);grid-template-rows:repeat(3,1fr);gap:5px;aspect-ratio:5/3}
.matrix button{position:relative;border-radius:7px;border:1px solid var(--vp-c-divider);background:var(--vp-c-bg-soft);cursor:pointer}
.matrix button:hover,.matrix button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:1px}
.matrix button[aria-pressed=true]{background:#4545ba;border-color:#6163dd}
.cells{position:absolute;inset:3px;display:grid;gap:2px}
.matrix i{border-radius:3px;background:var(--vp-c-default-2)}
.matrix button[aria-pressed=true] i{background:rgb(255 255 255 / 24%);display:grid;place-items:center}
.matrix button[aria-pressed=true] i::after{content:'';width:7px;height:7px;border-radius:100%;background:#fff}
.tiles small{color:var(--vp-c-text-2);font-size:13px}
.tiles figcaption{line-height:1.8;font-size:15px}
.shapes{font:600 17px/2.2 var(--vp-font-family-mono);color:var(--vp-c-brand-1)}
</style>
