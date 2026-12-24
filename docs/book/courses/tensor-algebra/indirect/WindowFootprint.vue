<script setup>
import { computed, reactive } from 'vue'
import '../unit.css'
const knobs = [
  ['s','步长',[1,2,3]], ['d','膨胀',[1,2,3]], ['p','左填充',[0,1,2]]
]
const pars=reactive({s:2,d:2,p:2})
const windows=computed(()=>Array.from({length:3},(_,t)=>
  [0,1,2].map(r=> t*pars.s+r*pars.d-pars.p)))
const inside=i=>i>=0 && i<9
const valid=computed(()=>windows.value.flat().filter(inside))
const counts=computed(()=>Array.from({length:9},(_,i)=> valid.value.filter(v=>v===i).length))
const size=computed(()=>new Set(valid.value).size)
const left=computed(()=>Math.min(...valid.value))
const right=computed(()=>Math.max(...valid.value))
const cover=i=> i>=left.value && i<=right.value
const low=computed(()=>Math.max(0, -pars.p))
const high=computed(()=>Math.min(8, 2*pars.s+2*pars.d-pars.p))
</script>
<template>
  <figure class="ta-figure" aria-label="滑动窗口与读取集合">
    <div v-for="[key,name,values] in knobs" :key="key" class="ta-row">
      <b class="control">{{ name }} {{ key }}</b>
      <button v-for="v in values" :key="v" :aria-pressed="pars[key]===v" @click="pars[key]=v">{{ v }}</button>
    </div>
    <div class="ta-label">窗口中的候选下标 · 灰色表示域外补零</div>
    <div v-for="(row,t) in windows" :key="t" class="line">
      <span>窗 {{ t }}</span>
      <span v-for="i in row" :key="i" :class="inside(i)?'ta-cell ta-hit':'ta-cell ta-empty'">{{ i }}{{ inside(i)?'':' ↦ 0' }}</span>
    </div>
    <div class="ta-label">上排为输入下标，下排为出现次数</div>
    <div class="nine">
      <div v-for="(count,i) in counts" :key="i">
        <div>{{ i }}</div>
        <div class="ta-cell" :class="count?'ta-hit':cover(i)?'ta-alt':''">{{ count }}</div>
      </div>
    </div>
    <figcaption aria-live="polite" class="ta-note">
      九格中 {{ 9-valid.length }} 格补零，另 {{ valid.length }} 格共用 {{ size }} 个输入。<br>
      <div class="extent"><span>先包围再裁剪</span><b>[{{ low }}, {{ high }}]</b><span>{{ high-low+1 }} 格</span></div>
      <div class="extent"><span>先裁剪再包围</span><b>[{{ left }}, {{ right }}]</b><span>{{ right-left+1 }} 格</span></div>
      最小连续区间内还有 {{ right-left+1-size }} 格未读。
    </figcaption>
  </figure>
</template>
<style scoped>
.control{width:6em}
.extent{display:grid;grid-template-columns:8em 1fr 3em;align-items:center;gap:4px;margin:4px 0}
.extent span:last-child{text-align:right}
.ta-figure button{min-width:37px}
.line{display:grid;grid-template-columns:3.7em repeat(3,minmax(0,1fr));gap:5px;margin:5px 0;align-items:center}
.ta-label{margin:15px 0 7px}
.nine{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:3px;text-align:center}
.ta-figure .ta-cell{min-width:0;padding:5px 0;font-size:14px}
</style>
