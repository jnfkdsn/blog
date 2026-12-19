<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
const count = ref(3)
const policy = ref(0)
const plans = ['立即启动', '空闲一拍', '保存进度再抢占']
const slots = computed(() => {
  const long = Array(6).fill('L')
  const short = 'ABC'.slice(0,count.value).split('')
  if (policy.value === 0) return [...long,...short]
  if (policy.value === 1) return ['空',...short,...long]
  return ['L',...short,...long.slice(1)]
})
const cells = computed(() => slots.value.map((id,i,all) => ({
  id, live: ['L',...'ABC'.slice(0,count.value)].filter(n =>
    (n==='L'||i>=1) && all.lastIndexOf(n)>=i).length
})))
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">时刻 1 到达
        <button v-for="n in [3,1,0]" :key="n" :aria-pressed="count===n" @click="count=n">{{n}} 条短作业</button>
      </div>
      <div class="opts">
        <button v-for="(p,i) in plans" :key="p" :aria-pressed="policy===i" @click="policy=i">{{p}}</button>
      </div>
      <div class="bars">
        <div v-for="(d,i) in cells" :key="i">
          <div class="column" :style="{height:(d.live*24)+'px'}">{{d.live}}</div>
          <b :class="{short:d.id!=='L'}">{{d.id}}</b><span>{{i}}</span>
        </div>
      </div>
      <div class="line"><span>完成于 {{slots.length}}</span><output aria-live="polite">总流时间 {{cells.reduce((s,d)=>s+d.live,0)}}</output></div>
    </div>
    <figcaption>横轴标每个单位区间的起点，字母是正在执行的作业。柱高为尚未完成的请求数，包含正在执行的那条。空闲方案即使没有短作业到达也等一拍。</figcaption>
  </figure>
</template>
<style scoped>
.bars{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;align-items:end;min-height:152px;text-align:center}
.column{background:var(--vp-c-brand-soft);border-top:2px solid var(--vp-c-brand-1)}
.bars b{display:block;border-radius:4px;background:var(--vp-c-brand-1);color:var(--vp-c-bg);margin:4px 0}
.bars b.short{background:var(--vp-c-text-2)}
</style>
