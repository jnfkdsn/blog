<script setup>
import { computed, ref } from 'vue'
const i = ref(1), j = ref(1), batch = ref(0)
const x = computed(() => [[1,-2,3],[0,1,batch.value ? 1 : -1]])
const w = [[1,0],[2,-1],[1,2]], b = [0.5,-0.5]
const products = (row,col) => x.value[row].map((v,r) => v*w[r][col])
const dot = (row,col) => products(row,col).reduce((a,c) => a+c,0)
const y = (row,col) => Math.max(0,dot(row,col)+b[col])
const m = computed(() => dot(i.value,j.value))
const fmt = v => v<0 ? '('+v+')' : String(v)
</script>

<template>
  <figure class="layer">
    <div class="batches" role="group" aria-label="选择输入批次">
      <button v-for="(label,r) in ['第一批 A','第二批 B']" :key="label" :aria-pressed="batch===r" @click="batch=r">{{label}}</button>
    </div>
    <div class="matrices">
      <div class="matrix">
        <b>样本 x</b>
        <div v-for="(row,r) in x" :key="r" class="row">
          <span v-for="(v,c) in row" :key="c" :class="{lit:r===i, changed:r===1 && c===2}">{{ v }}</span>
        </div>
      </div>
      <div class="matrix">
        <b>权重 w</b>
        <div v-for="(row,r) in w" :key="r" class="row">
          <span v-for="(v,c) in row" :key="c" :class="{lit:c===j}">{{ v }}</span>
        </div>
      </div>
      <div class="matrix right">
        <b>输出 y · 点选一格</b>
        <div v-for="r in [0,1]" :key="r" class="row">
          <button v-for="c in [0,1]" :key="c" :aria-label="'输出 '+r+' 行 '+c+' 列，'+y(r,c)"
            :aria-pressed="r===i && c===j" @click="i=r; j=c">{{ y(r,c) }}</button>
        </div>
      </div>
    </div>
    <figcaption aria-live="polite">
      <b>第 {{ i }} 行 × 第 {{ j }} 列</b>
      <div class="terms"><span v-for="(v,k) in x[i]" :key="k">{{ k ? '+ ' : '' }}{{ fmt(v) }} × {{ fmt(w[k][j]) }}</span> <strong>= {{m}}</strong></div>
      <div>加偏置　{{m}} + {{fmt(b[j])}} = {{m+b[j]}}</div>
      <div>ReLU　max(0, {{m+b[j]}}) = <strong>{{y(i,j)}}</strong></div>
    </figcaption>
    <small>下划线标出两批输入中唯一改变的数。</small>
  </figure>
</template>

<style scoped>
.layer { --ink:#066558; --tint:#d2f0e6; background:var(--vp-c-bg-soft); border:1px solid var(--vp-c-divider); border-radius:14px; padding:15px 10px 10px; margin:24px 0; font-size:15px; text-align:center; font-variant-numeric:tabular-nums }
:global(.dark .layer) { --ink:#8be4d3; --tint:#194842 }
.batches,.matrices,.terms,.row { display:flex; justify-content:center; align-items:center; gap:6px; flex-wrap:wrap }
button { border:1px solid var(--vp-c-divider); background:var(--vp-c-bg); border-radius:7px; min-height:38px; padding:0 12px }
button[aria-pressed=true] { color:var(--ink); background:var(--tint); outline:1px solid var(--ink); font-weight:650 }
button:focus-visible { outline:3px solid var(--vp-c-brand-1) }
.matrices { gap:14px 7%; margin:16px auto; align-items:start }
.matrix b { font-size:14px; display:block; margin-bottom:5px }
.row { flex-wrap:nowrap; gap:3px; margin-bottom:3px }
.row span { border-radius:4px; line-height:32px; min-width:30px; background:var(--vp-c-bg) }
.row .lit { background:var(--tint); color:var(--ink); font-weight:600 }
.row button { width:54px; padding:0 }
.changed { text-decoration:underline; text-underline-offset:4px }
figcaption { padding:10px 4px; background:var(--vp-c-bg); border-radius:9px; line-height:1.7 }
strong { color:var(--ink) }
small { display:block; color:var(--vp-c-text-2); margin-top:8px }
@media(max-width:490px){.right { flex-basis:100% } .row button { width:78px } .layer { font-size:14px } }
</style>
