<script setup>
import {computed, reactive} from 'vue'
import '../unit.css'
const state=reactive({k:3,s:1,d:1,l:0,r:0})
const knobs=[['k','核长',[2,3,4]],['s','步长',[1,2,3]],['d','膨胀',[1,2,3]],['l','左补',[0,1,2]],['r','右补',[0,1,2]]]
const presets=[['连续',[3,1,1,0,0]],['漏采样',[2,2,2,0,0]],['两端补零',[3,2,1,1,1]],['无完整窗',[3,1,3,0,0]]]
function select(vals){knobs.forEach(([k],i)=>state[k]=vals[i])}
const width=computed(()=>1+state.d*(state.k-1))
const rows=computed(()=>{
  const {k,s,d,l,r}=state
  const n=5+l+r
  return Array.from({length:Math.max(0,1+Math.floor((n-width.value)/s))},
    (_,t)=>Array.from({length:k},(_,j)=>t*s+j*d-l))
})
const counts=computed(()=>Array.from({length:5},(_,i)=>rows.value.filter(row=>row.includes(i)).length))
const missing=computed(()=>counts.value.flatMap((v,i)=>v?[]:[i]))
</script>
<template>
  <figure class="ta-figure">
    <figcaption>长度 5 的信号 · 窗口表与输入覆盖次数</figcaption>
    <div class="ta-bar">
      <button v-for="[name,vals] in presets" :key="name" @click="select(vals)">{{ name }}</button>
    </div>
    <div class="knobs">
      <label v-for="[key,name,vals] in knobs" :key="key">{{ name }}
        <select v-model.number="state[key]"><option v-for="v in vals" :key="v" :value="v">{{ v }}</option></select>
      </label>
    </div>
    <p>补齐后长 {{ 5+state.l+state.r }}，占宽 {{ width }}，共 {{ rows.length }} 窗。</p>
    <div v-if="rows.length" class="ta-grid" :style="{'--n':state.k+1}">
      <template v-for="(row,t) in rows" :key="t">
        <small>窗 {{ t }}</small>
        <span v-for="i in row" :key="i" class="ta-cell" :class="i<0||i>=5?'ta-alt':'ta-hit'">{{ i<0||i>=5?'补零':'源 '+i }}</span>
      </template>
    </div>
    <div v-else class="ta-empty">窗口表有 0 行、{{ state.k }} 列。</div>
    <div class="ta-grid totals" style="--n:5">
      <small v-for="i in 5" :key="i">源 {{ i-1 }}</small>
      <b class="ta-cell" v-for="(n,i) in counts" :key="i" :class="n?'ta-hit':'ta-alt'">{{ n }} 次</b>
    </div>
    <div class="ta-note" aria-live="polite">{{ missing.length?'无法从窗口恢复的位置为 '+missing.join('、')+'。':'全覆盖。每格都可以累加后除以自己的次数。' }}</div>
  </figure>
</template>
<style scoped>
.knobs {display:grid;grid-template-columns:repeat(5,1fr);gap:5px}
label {display:grid;text-align:center;gap:4px;font-size:13px}
select {background:var(--vp-c-bg);border:1px solid var(--ta-stroke);text-align:center;padding:6px 0;border-radius:4px;cursor:pointer;appearance:auto}
.totals {margin-top:18px}
.ta-grid {align-items:center}
.ta-grid .ta-cell {padding-inline:2px;font-size:13px}
</style>
