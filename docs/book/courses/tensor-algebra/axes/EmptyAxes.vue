<script setup>
import { ref, computed } from 'vue'
import '../unit.css'
const dims = [[2,3], [0,3], [2,0], [0,0], [1,1]]
const chosen = ref(2)
const m = computed(() => dims[chosen.value][0])
const n = computed(() => dims[chosen.value][1])
const rows = computed(() => Array.from({length:m.value}, (_,i) => {
  const items = Array.from({length:n.value}, (_,j) => i*n.value+j+1)
  return {items, sum: items.reduce((a,b)=>a+b,0)}
}))
</script>

<template>
  <figure class="ta-figure" aria-label="行数和列数怎样改变逐行求和">
    <div class="ta-label">选择输入形状，沿列求和</div>
    <div class="ta-bar">
      <button v-for="([r,c],i) in dims" :key="i" :aria-pressed="chosen===i" @click="chosen=i">{{ r }} × {{ c }}</button>
    </div>
    <div class="ta-row" v-for="(row,i) in rows" :key="i">
      <span class="ta-label">行 {{ i }}</span>
      <span class="ta-cell" v-for="v in row.items" :key="v">{{ v }}</span>
      <span v-if="!n" class="ta-empty">没有加数</span>
      <span>→</span><span class="ta-cell ta-hit">{{ row.sum }}</span>
    </div>
    <div class="ta-empty" v-if="!m">没有行，不产生输出位置</div>
    <figcaption class="ta-note" aria-live="polite">
      读取 {{ m*n }} 次，初始化 {{ m }} 次。<br>
      输出形状 ({{ m }},)，值为 [{{ rows.map(r=>r.sum).join(', ') }}]。
    </figcaption>
  </figure>
</template>
