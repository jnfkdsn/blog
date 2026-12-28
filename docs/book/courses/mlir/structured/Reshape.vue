<script setup>
import {ref, computed} from 'vue'
const n = ref(3)
const p = ref(3)
const row = computed(() => Math.floor(p.value/n.value))
</script>

<template>
  <section class="bench" aria-label="合并后同一行的两种展开">
    <div class="bar">
      <button v-for="w in [3,2]" :key="w" :aria-pressed="n===w" @click="n=w">{{6/w}} × {{w}}</button>
      <small>最后一轴固定取 t = 2</small>
    </div>
    <small>合并后按 p 选一行</small>
    <div class="grid flat">
      <button v-for="r in 6" :key="r" :aria-pressed="r-1===p" @click="p=r-1">{{r-1}}</button>
    </div>
    <small>展开后每格标出它来自第几行</small>
    <div class="grid" :style="{gridTemplateColumns:'repeat('+n+',1fr)'}">
      <div v-for="r in 6" :key="r" :class="{hot:r-1===p}">[{{Math.floor((r-1)/n)}},{{(r-1)%n}}] ← {{r-1}}</div>
    </div>
    <div class="result" aria-live="polite">p = {{p}} = {{row}} × {{n}} + {{p%n}}<br>
      F[{{p}},2] 回到坐标 [{{row}},{{p%n}},2]。
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.grid {display:grid; gap:4px; margin:.5rem 0 .8rem}
.grid > * {padding:.45rem 0; border-radius:6px; text-align:center; background:var(--vp-c-bg); font-size:.88rem}
.grid .hot {color:var(--tone); box-shadow:inset 0 0 0 2px var(--tone);font-weight:650}
.flat {grid-template-columns:repeat(6,1fr)}
.bench .flat button {justify-content:center;padding:.2rem}
</style>
