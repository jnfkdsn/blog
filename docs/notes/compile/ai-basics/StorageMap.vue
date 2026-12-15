<script setup>
import { computed, ref } from 'vue'

const layouts = [[3, 1], [1, 2]]
const layout = ref(0)
const column = ref(0)
const x = [[-6, 0, -6], [2, 3, -1]]
const strides = computed(() => layouts[layout.value])
const position = (i, j) => i * strides.value[0] + j * strides.value[1]
const order = computed(() => x.flatMap((row, i) => row.map((value, j) =>
  ({ value, i, j, offset: position(i, j) }))).sort((a, b) => a.offset - b.offset))
const minus = v => String(v).replace('-', '−')
</script>

<template>
  <figure class="tensor-demo storage-map" aria-label="改变存储次序，查看一列的两个地址">
    <div class="choices" role="group" aria-label="存储步长">
      <button v-for="(s, k) in layouts" :key="k" type="button"
        :aria-pressed="layout === k" @click="layout = k">
        {{ k === 0 ? '逐行' : '逐列' }} ({{ s.join(', ') }})
      </button>
    </div>
    <div class="caption">选一列，观察同一对数在下面的位置</div>
    <div class="logical" role="group" aria-label="选择矩阵的一列">
      <button v-for="j in [0,1,2]" :key="j" type="button"
        :aria-pressed="j === column" @click="column = j">
        <span>第 {{ j }} 列</span>
        <span v-for="i in [0,1]" :key="i" class="numeric">{{ minus(x[i][j]) }}</span>
      </button>
    </div>
    <div class="caption">依存储偏移从小到大排列</div>
    <div class="linear">
      <div v-for="cell in order" :key="cell.offset" :class="{ chosen: column === cell.j }">
        <div class="numeric">{{ minus(cell.value) }}</div>
        <div class="offset">{{ cell.offset }}</div>
      </div>
    </div>
    <div role="status" aria-atomic="true" class="readout">
      第 {{ column }} 列的 {{ minus(x[0][column]) }} 和 {{ minus(x[1][column]) }}
      在偏移 <b>{{ position(0,column) }}、{{ position(1,column) }}</b> 处，
      相差 {{ strides[0] }} 个元素的位置。
    </div>
  </figure>
</template>

<style src="./tensor-demo.css"></style>
<style scoped>
.storage-map .choices button { flex: 1; padding: 8px 3px; }
.logical, .linear { display: grid; text-align: center; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.logical button { padding: 6px 0; }
.logical span { display: block; }
.numeric { font-size: 19px; line-height: 1.7; }
.caption { margin: 16px 0 6px; }
.linear { grid-template-columns: repeat(6, 1fr); gap: 3px; }
.linear > div { border-radius: 5px; background: var(--vp-c-bg-soft); padding-top: 3px; }
.linear .chosen { background: var(--ready-bg); color: var(--ready); font-weight: 600; box-shadow: inset 0 0 0 1px; }
.offset { border-top: 1px solid var(--edge); font-size: 13px; padding: 2px; }
.linear .chosen .offset { border-color: var(--ready); }
</style>
