<script setup>
import {ref,computed} from 'vue'
const pairs=[
  [1.08,1.496],
  [1.08,1.50125],
  [1.072,1.496],
  [1.08,1.504],
  [1.08,1.504],
  [1.08,1.504],
  [1.078,1.50175],
  [1.0795,1.504],
  [1.07875,1.50225],
  [1.072,1.50325],
  [1.08,1.504],
  [1.07825,1.5035],
  [1.08,1.504],
  [1.08,1.504],
  [1.08,1.504],
  [1.08,1.504],
  [1.07775,1.504],
  [1.0795,1.504],
  [1.0785,1.504],
  [1.08,1.50225],
  [1.08,1.504],
  [1.07825,1.496],
  [1.08525,1.50375],
  [1.07725,1.504],
  [1.08,1.496],
  [1.07725,1.504],
  [1.077,1.55025],
  [1.08,1.504],
  [1.072,1.5035],
  [1.08,1.504],
  [1.07825,1.504],
  [1.08,1.504],
  [1.08,1.504],
  [1.128,1.504],
  [1.07925,1.502],
  [1.128,1.5015],
  [1.07825,1.50225],
  [1.07975,1.504],
  [1.08,1.50375],
  [1.08,1.504]
]
const k=ref(0), group=ref(0)
const active=i=>group.value===0||(i%2===group.value-1)
const delta=i=>pairs[i][1]-pairs[i][0]
const ids=computed(()=>pairs.map((p,i)=>i).filter(active))
const median=computed(()=>{
 const d=ids.value.map(delta).sort((a,b)=>a-b)
 return ((d[d.length/2-1]+d[d.length/2])/2).toFixed(3)
})
</script>

<template>
  <section class="bench device-plot domain study" aria-label="四十对设备回放的同轮耗时差">
    <b>跳过版减正常版，每个柱子是一对</b>
    <div class="bar">
     <button v-for="(v,n) in ['全部','正常版先','跳过版先']" :key="n" :aria-pressed="group===n" @click="group=n;k=ids[0]">{{v}}</button>
    </div>
    <small>差值从 0 向上，顶线为 0.5 微秒。横轴按原始轮次排列。</small>
    <div class="plot" aria-hidden="true">
     <span v-for="(_,i) in pairs" :key="i" :class="{picked:i===k,inactive:!active(i)}" :style="{height:delta(i)*200+'%'}"></span>
    </div>
    <div class="line"><label>轮次 {{k}}<input type="range" :min="ids[0]" :max="ids[ids.length-1]" :step="group?2:1" v-model.number="k"></label></div>
    <div class="cells">
     <span><small>正常</small>{{pairs[k][0].toFixed(5)}}</span>
     <span><small>跳过</small>{{pairs[k][1].toFixed(5)}}</span>
     <span class="on"><small>同轮差</small>{{delta(k).toFixed(5)}}</span>
    </div>
    <div class="result" aria-live="polite">第 {{k}} 轮{{k%2?'跳过版':'正常版'}}先跑。选中 {{ids.length}} 对，差值中位数 <b>+{{median}} 微秒</b>。</div>
  </section>
</template>

<style scoped>
@import './study.css';
.plot {height:110px;display:flex;align-items:end;gap:2px;margin:.55rem 0 .75rem;border-block:1px solid var(--vp-c-divider)}
.plot span {flex:1;background:var(--vp-c-text-3);border-radius:2px 2px 0 0}
.plot span.inactive {opacity:.1}
.plot span.picked {background:var(--tone);outline:1px solid var(--tone)}
</style>
