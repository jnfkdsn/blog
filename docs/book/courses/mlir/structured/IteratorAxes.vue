<script setup>
import { ref, computed } from 'vue'
const wrong = ref(false)
const col = ref(1)
const x = [[4, 7, 9], [2, 1, 8]]
const initial = [10, 20, 30]
const partial = computed(() => initial[col.value] + x[0][col.value])
</script>

<template>
  <section class="bench" aria-label="按列求和中可以同时执行的更新">
    <strong>按列求和中可以同时执行的更新</strong>
    <div class="bar">
      <button :aria-pressed="!wrong" @click="wrong=false">只并行 j</button>
      <button :aria-pressed="wrong" @click="wrong=true">同时并行 i、j</button>
    </div>
    <small>点选一列。按当前声明，同一组的迭代点可以同时执行。</small>
    <div class="matrix">
      <div v-for="(init, j) in initial" :key="j" :class="{picked:j===col}">
        <button :aria-pressed="j===col" @click="col=j">列 {{ j }}</button>
        <small>初值 {{ init }}</small>
        <div v-for="(row,i) in x" :key="i" class="point" :class="{risk:wrong && j===col}">
          <small>第 {{ wrong ? 1 : i+1 }} 组</small>
          <span>({{ i }},{{ j }})</span> <b>+{{ row[j] }}</b>
        </div>
        <div class="dst">↓ Y[{{ j }}]</div>
      </div>
    </div>
    <div class="result" aria-live="polite">
      <template v-if="wrong">第 1 组里有两次写 Y[{{ col }}]。若都读到 {{ initial[col] }}，一边想写 {{ partial }}，另一边想写 {{ initial[col]+x[1][col] }}，谁也没有读到对方的更新。</template>
      <template v-else>第 1 组先把 Y[{{ col }}] 从 {{ initial[col] }} 更新到 {{ partial }}。第 2 组读到 {{ partial }}，再加 {{ x[1][col] }} 得到 <b>{{ partial+x[1][col] }}</b>。</template>
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.matrix{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px;margin-top:.8rem;text-align:center}
.matrix>div{border-radius:9px;padding:.4rem 0;border:1px solid transparent}
.matrix .picked{background:var(--vp-c-brand-soft);border-color:var(--tone)}
.matrix button{justify-content:center;padding:.28rem .45rem;width:86%}
.point{padding:.32rem .1rem;background:var(--vp-c-bg);margin:.37rem .18rem;border-radius:6px;font-variant-numeric:tabular-nums;font-size:.85rem}
.matrix .risk {box-shadow:inset 0 0 0 1px var(--vp-c-warning-1)}
.point span,.point b{display:inline-block}
.dst{font-weight:600}
</style>
