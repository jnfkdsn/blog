<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
// All times in integer picoseconds. Different scales allow a 20 ps margin to be seen.
const t=ref(1800), skew=ref(0)
const paths=computed(()=>[
 {title:'建立 · 下一次采样',edge:t.value+skew.value,data:1600,margin:t.value+skew.value-1750,lo:1150,hi:2500},
 {title:'保持 · 这一次采样',edge:skew.value,data:120,margin:20-skew.value,lo:-280,hi:280}])
const x=(p,t)=>12+276*(t-p.lo)/(p.hi-p.lo)
const ns=t=>(t/1000).toFixed(2)
</script>
<template>
<div class="ckt">
 <div class="bar"><label>周期 T <input type="range" min="1500" max="2200" step="10" v-model.number="t">{{ns(t)}} ns</label>
 <label>偏差 δ <input type="range" min="-100" max="100" step="10" v-model.number="skew">{{ns(skew)}} ns</label>
 <button @click="skew=50">晚到 0.05 ns</button></div>
 <div class="small">两幅图单独放大。色带为接收窗口，虚线为采样沿，圆点为数据到达界限。</div>
 <div v-for="(p,i) in paths" :key="i" style="margin-top:13px">
  <b>{{p.title}}</b>　{{ns(p.edge)}} ns
  <svg viewBox="0 0 300 64" role="img" :aria-label="p.title+'裕量 '+ns(p.margin)+' 纳秒'">
   <rect :x="x(p,p.edge-150)" y="1" :width="x(p,250)-x(p,0)" height="33" fill="var(--tint)" stroke="var(--sel)"/>
   <path d="M12 22H288" class="line"/>
   <path :d="'M '+x(p,p.edge)+' 0 v36'" stroke="var(--ink)" stroke-dasharray="3 2"/>
   <circle :cx="x(p,p.data)" cy="22" r="5" fill="var(--sel)"/>
   <text x="5" y="54">{{ns(p.lo)}}</text><text x="295" y="54" text-anchor="end">{{ns(p.hi)}} ns</text>
  </svg>
  <div>{{i?'最早改变':'最迟稳定'}} {{ns(p.data)}} ns，{{i?'不得早于':'不得晚于'}} {{ns(p.edge+(i?100:-150))}} ns</div>
  <div class="answer" aria-live="polite">裕量 {{ns(p.margin)}} ns · {{p.margin<0?'不满足':p.margin===0?'恰好满足':'满足'}}</div>
 </div>
</div>
</template>
