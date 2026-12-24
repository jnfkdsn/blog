<script setup>
import { ref, computed } from 'vue'
const budget = ref(7)
const width = ref(8)
const plan = computed(() => {
  const B=width.value, C=budget.value
  const n=Math.floor(17/B)
  const full=Math.min(n, Math.floor(C/B))
  const saved=full*B+(full*B+17%B<=C ? 17%B : 0)
  const rows=Array.from({length:n+1},(_,q)=>({
    start:q*B, stop:Math.min((q+1)*B,17),
    kept:q<n ? q<full : saved>full*B
  }))
  return {rows,saved,again:rows.filter(g=>!g.kept).length}
})
</script>
<template>
  <figure class="group-budget">
    <div class="options" role="group" aria-label="固定组宽">
      组宽
      <button v-for="n in [4,8,16]" :key="n" type="button" :aria-pressed="width===n" @click="width=n">{{n}}</button>
    </div>
    <label>预算 {{budget}} 格
      <input type="range" v-model.number="budget" min="0" max="17" step="1">
    </label>
    <div class="block" v-for="(row,k) in plan.rows" :key="k">
      <span>组 {{k}}</span>
      <span class="bar" :class="{kept:row.kept}">
        <i :style="{width:(row.stop-row.start)/width*100+'%'}"></i>
        <span>{{ row.start === row.stop-1 ? '列 '+row.start : '列 '+row.start+'–'+(row.stop-1) }}</span>
      </span>
      <strong>{{row.kept?'留':'重算'}} {{row.stop-row.start}} 格</strong>
    </div>
    <div aria-live="polite" class="counts">
      <div>已留 {{plan.saved}} 格，空余 {{budget-plan.saved}} 格。第二遍调用 {{plan.again}} 组。</div>
      <div>两遍求值合计</div>
      <div class="compare"><span>固定组　<b>{{34-plan.saved}}</b> 次</span><span>按格　<b>{{34-budget}}</b> 次</span></div>
    </div>
    <figcaption>条的长度表示有效列数。整组大小相同时，优先保留靠前的组。</figcaption>
  </figure>
</template>
<style scoped>
.group-budget{--tint:#ffe4c9;--kept:#b4e9dd;--ink:#076659;background:var(--vp-c-bg-soft);margin:24px 0;border-radius:14px;padding:16px;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.75}
:global(.dark .group-budget){--tint:#5b381d;--kept:#145149;--ink:#87ead5}
.options,label,.block,.compare{display:flex;align-items:center;gap:10px}
button{padding:4px 16px;min-height:36px;border:1px solid var(--vp-c-divider);border-radius:8px;background:var(--vp-c-bg)}
button[aria-pressed=true]{color:var(--ink);background:var(--kept);border-color:currentColor;font-weight:bold}
button:focus-visible{outline:2px solid var(--ink)}
label{margin:14px 0}input{flex:1;min-width:50px;cursor:pointer;accent-color:var(--ink)}
.block{margin:6px 0}.bar{background:var(--vp-c-bg);flex:1;position:relative;border-radius:5px;overflow:hidden;padding:4px 9px}
.bar i{position:absolute;left:0;top:0;bottom:0;background:var(--tint)}.kept i{background:var(--kept)}
.bar span{position:relative}.block strong{min-width:75px;text-align:right}.kept + strong{color:var(--ink)}
.counts{margin:16px 0 8px;border-top:1px solid var(--vp-c-divider);padding-top:10px}
.compare{gap:24px}.compare b{font-size:20px}figcaption{color:var(--vp-c-text-2);font-size:13px}
@media(max-width:500px){.group-budget{padding:12px;font-size:13px}.block{gap:7px}.block strong{min-width:66px}.compare{gap:14px}}
</style>
