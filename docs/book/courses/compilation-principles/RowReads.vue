<script setup>
import { computed, ref } from 'vue'
const last = ref(4), i = ref(0), j = ref(0)
const t = computed(()=>[[3,-1,2,last.value],[1,2,1,1]])
const maxima = computed(()=>t.value.map(row=>Math.max(...row)))
const best = computed(()=>maxima.value[i.value])
const cell = computed(()=>t.value[i.value][j.value])
</script>
<template>
  <figure class="read-row">
    <label>第 0 行的末项 <b>{{ last }}</b>
      <input v-model.number="last" aria-label="第 0 行的末项" type="range" min="1" max="5" step="1">
    </label>
    <div class="tables">
      <div>
        <b>原始分数 t</b>
        <div v-for="(row,r) in t" :key="r" class="r-grid" :class="{source:r===i}">
          <span v-for="(v,c) in row" :key="c" :class="{left:r===i&&c===j,best:r===i&&v===best}">{{ v }}</span>
        </div>
      </div>
      <div>
        <b>点选差值 y</b>
        <div v-for="(row,r) in t" :key="r" class="r-grid">
          <button v-for="(v,c) in row" :key="c" :aria-label="'输出行 '+r+' 列 '+c"
            :aria-pressed="r===i&&c===j" @click="i=r;j=c">{{ v-maxima[r] }}</button>
        </div>
      </div>
    </div>
    <p>底色标出求最大值的范围。方框选中左项，下划线标出最大值。</p>
    <figcaption aria-live="polite">
      <div>第 {{i}} 行的最大值为 {{best}}</div>
      <strong>y[{{i}}, {{j}}] = {{cell}} − {{best}} = {{cell-best}}</strong>
    </figcaption>
  </figure>
</template>
<style scoped>
.read-row { --mark:#066558; --pale:#cdeee6; padding:14px 10px; text-align:center; border-radius:12px; background:var(--vp-c-bg-soft); margin:24px 0; font-variant-numeric:tabular-nums }
:global(.dark .read-row) { --mark:#9ce7d6;--pale:#164541 }
.tables, label { display:flex; align-items:center; gap:10px; justify-content:center; flex-wrap:wrap; font-size:14px }
.tables { gap:18px 6%; margin:16px 0 12px }
input { appearance:auto; width:clamp(90px,30%,170px);accent-color:var(--mark) }
.r-grid { display:grid; grid-template-columns:repeat(4,42px); gap:5px; margin-top:6px }
.r-grid > * { border:1px solid var(--vp-c-divider); border-radius:6px; background:var(--vp-c-bg); line-height:38px }
.source span,button[aria-pressed=true] { color:var(--mark);background:var(--pale); font-weight:600 }
.left,button[aria-pressed=true] { outline:2px solid var(--mark) }
.best { text-decoration:underline 2px; text-underline-offset:5px }
button:focus-visible { outline-offset:2px;outline:2px solid var(--vp-c-brand-1) }
.read-row p { font-size:13px; line-height:1.6; color:var(--vp-c-text-2); margin:10px }
figcaption { border-radius:8px; padding:8px; background:var(--vp-c-bg); font-size:14px }
strong { font-size:17px; color:var(--mark) }
</style>
