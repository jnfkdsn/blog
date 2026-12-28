<script setup>
import {ref,computed} from 'vue'
const k=ref(1), zero=ref(false), both=ref(false)
const b=computed(()=>zero.value?0:10)
const c=computed(()=>[8,14,18][k.value])
const term=(where)=>{
  const row=[8+(where===1?b.value:0)]
  for (const p of [6,4].slice(0,k.value)) row.push(row[row.length-1]+p+(where===2?b.value:0))
  return row.join(' → ')
}
</script>
<template>
  <section class="bench" aria-label="三种偏置位置与两个可观察结果">
    <div class="bar">K
      <button v-for="n in [0,1,2]" :key="n" :aria-pressed="k===n" @click="k=n">{{n}}</button>
    </div>
    <div class="bar">
      <label><input type="checkbox" v-model="zero">偏置改为 0</label>
      <label><input type="checkbox" v-model="both">还要 C</label>
    </div>
    <small>每行从初值列到归约结束。最后一列给出 Z。</small>
    <div v-for="(name,i) in ['后加','先加','每项都加']" :key="i" class="trial">
      <strong>{{name}}</strong>
      <div>{{term(i)}}<small v-if="i===0">结束后 + {{b}}</small></div>
      <b>{{c+b*(i===2?k:1)}}</b>
    </div>
    <div class="result" aria-live="polite">
      应交付 {{both ? 'C = '+c+'，' : ''}}Z = {{c+b}}。{{(k===1||zero)?'这里看不出每项都加的错误。':'每项都加的偏差为 '+((k-1)*b)+'。'}}
      <div v-if="both">{{zero?'偏置为零时，可以用同一数值构造两份结果。':'先加方案的归约直接给出 Z，还缺 C 的来源。'}}</div>
    </div>
  </section>
</template>
<style scoped>
@import '../rewriting/workbench.css';
.trial {display:grid;grid-template-columns:5em auto 2em;align-items:center;margin-top:.45rem;border-radius:7px;background:var(--vp-c-bg);padding:.55rem}
.trial b {text-align:right}
</style>
