<script setup>
import { computed,ref } from 'vue'
import interventions from '../../../../../examples/language-models/research/results/interventions.csv?raw'
import './research.css'
const d = ref(6)
const step = ref(40)
const steps = [20,40,80,154,160]
const runs = interventions.trim().split('\n').slice(1).map(line=>{
  const [seed,train,n,wide,t,dist,accuracy,agree,conflict,loss]=line.split(',')
  return {train,n:+n,wide:+wide,t:+t,d:+dist,acc:+accuracy*100,loss:+loss}
})
const avg = (runs,key)=>runs.reduce((sum,r)=>sum+r[key],0)/runs.length
const groups = computed(()=>['local','global'].map((train,i)=>({
  name:i?'G 全局':'L 局部',color:i?'var(--select)':'var(--active)',
  points:steps.map(n=>{
    const a=runs.filter(r=>r.train===train && r.n===n && r.t===16 && r.d===d.value && r.wide===i)
    return {n,acc:avg(a,'acc'),lo:Math.min(...a.map(p=>p.acc)),hi:Math.max(...a.map(p=>p.acc)),loss:avg(a,'loss')}
  })
})))
const x=n=>57+(n-20)*2.91
const y=a=>186-1.59*a
const point=g=>g.points.find(p=>p.n===step.value)
</script>

<template>
  <figure class="lm-study outcomes">
    <div class="row">
      <b>训练步数与准确率</b>
      <div class="switch"><button v-for="n in [6,12]" :key="n" :aria-pressed="d===n" @click="d=n">距离 {{n}}</button></div>
    </div>
    <svg viewBox="0 0 494 228" role="img" :aria-label="'距离 '+d+'，L 与 G 同一掩码下训练与测试的平均准确率'">
      <g v-for="v in [0,50,100]" :key="v">
        <line x1="50" x2="474" :y1="y(v)" :y2="y(v)" stroke="var(--edge)" />
        <text x="44" :y="y(v)+6" text-anchor="end">{{v}}</text>
      </g>
      <g v-for="n in [20,40,80,160]" :key="n"><text :x="x(n)" y="214" text-anchor="middle">{{n}}</text></g>
      <line :x1="x(step)" :x2="x(step)" y1="16" y2="187" stroke-dasharray="5 5" stroke="currentColor" />
      <g v-for="g in groups" :key="g.name">
        <polyline :points="g.points.map(p=>[x(p.n),y(p.acc)].join(',')).join(' ')" :stroke="g.color" fill="none" stroke-width="3" />
        <circle v-for="p in g.points" :key="p.n" :cx="x(p.n)" :cy="y(p.acc)" :r="p.n===step?7:4" :fill="g.color"/>
      </g>
    </svg>
    <div class="switch"><button v-for="n in steps" :key="n" @click="step=n" :aria-pressed="step===n">{{n}}</button></div>
    <div class="values" aria-live="polite">
      <div class="readout" v-for="g in groups" :key="g.name">
        <b :style="{color:g.color}">{{g.name}} · 第 {{step}} 步</b>
        <div>答对 {{point(g).acc.toFixed(2)}}%</div>
        <div>损失 {{point(g).loss.toFixed(3)}}</div>
        <div class="label">五次准确率范围</div>
        <div>{{point(g).lo.toFixed(1)}}–{{point(g).hi.toFixed(1)}}%</div>
      </div>
    </div>
    <figcaption>横轴为更新步数，纵轴为准确率（%）。折线只连接五次训练的平均测点。范围取五次的最小与最大值。</figcaption>
  </figure>
</template>

<style scoped>
.outcomes svg{width:100%;display:block;margin:8px 0}
.outcomes text{fill:var(--faint);font-size:21px}
.values{display:grid;gap:8px;margin-top:10px;grid-template-columns:repeat(auto-fit,minmax(min(140px,100%),1fr))}
</style>
