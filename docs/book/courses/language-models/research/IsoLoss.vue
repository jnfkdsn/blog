<script setup>
import { computed, ref, watch } from 'vue'
import records from '../../../../../examples/language-models/research/runs.csv?raw'
import './research.css'

const rows = records.trim().split('\n').slice(1).map(row => {
  const [corpus,k,n,d,l,id,max,step,loss] = row.split(',')
  return {corpus,k:+k,n:+n,step:+step,loss:+loss}
})
const k = ref(4)
const points = computed(() => rows.filter(r=>r.corpus==='rw' && r.k===k.value))
const best = computed(() => points.value.reduce((a,b)=>a.loss<=b.loss?a:b))
const selected = ref(best.value.n)
watch(k,()=>{selected.value=best.value.n})
const item = computed(()=>points.value.find(p=>p.n===selected.value)||best.value)
const high = computed(()=>Math.max(...points.value.map(p=>p.loss)))
const sx = p=>80+428*(Math.log(p.n/points.value[0].n)/Math.log(points.value.at(-1).n/points.value[0].n))
const sy = p=>185-143*(p.loss-best.value.loss)/(high.value-best.value.loss)
const size = p=>(p.n/1e6).toFixed(0)
</script>

<template>
  <figure class="lm-study iso">
    <div class="row"><b>RefinedWeb · 第 {{ k }} 号档</b><span>{{ 2**k }} × 10¹⁷ FLOPs</span></div>
    <input type="range" min="0" max="7" v-model.number="k" aria-label="训练预算档号" />
    <div class="label">验证损失 ↑</div>
    <svg viewBox="0 0 550 230" role="img" :aria-label="'第 '+k+' 号档，最低验证损失 '+best.loss.toFixed(5)+'，规模 '+size(best)+' 百万'">
      <g v-for="y in [42,113.5,185]" :key="y">
        <line x1="71" x2="520" :y1="y" :y2="y" stroke="var(--edge)" />
        <text x="65" :y="y+7" text-anchor="end">{{ (high-(high-best.loss)*(y-42)/143).toFixed(2) }}</text>
      </g>
      <polyline :points="points.map(p=>[sx(p),sy(p)].join(',')).join(' ')" stroke="var(--faint)" stroke-width="2" fill="none"/>
      <g v-for="p in points" :key="p.n">
        <circle :cx="sx(p)" :cy="sy(p)" :r="p===best?9:6" :fill="p===best?'var(--active)':'var(--select)'"/>
        <circle v-if="p===item" :cx="sx(p)" :cy="sy(p)" r="15" fill="none" stroke="var(--warn)" stroke-width="3"/>
        <text :x="sx(p)" y="223" text-anchor="middle">{{size(p)}}</text>
      </g>
    </svg>
    <div class="label">模型规模（百万参数，对数轴）→</div>
    <div class="switch">
      <button v-for="p in points" :key="p.n" :aria-pressed="p===item" @click="selected=p.n">{{size(p)}} M</button>
    </div>
    <div class="readout" aria-live="polite">
      <b>{{ (item.n/1e6).toFixed(2) }} M</b>　训练 {{ (item.step*256*2048/1e8).toFixed(2) }} 亿词元<br>
      验证损失 {{item.loss.toFixed(5)}}　{{item===best?'本档最低':'高出 '+(item.loss-best.loss).toFixed(5)}}
    </div>
    <figcaption>每向右拖一格，预算翻倍。横纵坐标按本档数据调整。大实心点是实测最低点，圆环标出选中项。连线仅帮助比较相邻观测。最后一档留给下一篇。</figcaption>
  </figure>
</template>

<style scoped>
.iso svg{display:block;width:100%;max-width:540px;margin:auto;fill:var(--faint);font-size:20px;font-family:var(--vp-font-family-mono)}
.iso .switch{margin:.7rem 0}
</style>
