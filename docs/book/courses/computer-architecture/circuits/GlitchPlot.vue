<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const delay=ref(2), extra=ref(false)
const rows=computed(()=>[
 ['S',1,[0]],['¬S',0,[delay.value]],['R',1,[1]],['L',0,[1+delay.value]],
 ['Y',1,extra.value||!delay.value?[]:[2,2+delay.value]]
])
const x=t=>50+36*t
function path(start,edges){
  let v=start,d='M 31 '+(v?0:20)
  for(const t of edges){v=1-v;d+=' H '+x(t)+' V '+(v?0:20)}
  return d+' H 314'
}
</script>
<template>
<div class="ckt">
 <div class="bar"><label>非门 {{delay}} ns <input type="range" min="0" max="4" v-model.number="delay"></label>
 <label><input type="checkbox" v-model="extra"> 补上 AB 项</label></div>
 <svg viewBox="0 0 323 211" role="img" aria-label="S 从高变低，比较两路到达与输出毛刺">
  <rect v-if="delay&&!extra" :x="x(2)" y="149" :width="36*delay" height="30" fill="var(--tint)"/>
  <g v-for="i in [0,1,2,3,4,5,6,7]" :key="i">
   <path :d="'M '+x(i)+' 4 v176'" stroke="var(--wire)" stroke-dasharray="3 3"/>
   <text :x="x(i)" y="197" text-anchor="middle">{{i}}</text>
  </g>
  <text x="4" y="197">ns</text>
  <g v-for="([label,start,edges],i) in rows" :key="label" :transform="'translate(0 '+(10+i*36)+')'">
    <text x="1" y="15">{{label}}</text><path :class="i===4?'on':'line'" :d="path(start,edges)"/>
  </g>
 </svg>
 <div class="small">每行上方为 1，下方为 0。与门和或门各 1 ns。</div>
 <div class="answer" aria-live="polite">{{extra?'A、B 恒为 1，附加项使 Y 始终为 1。':delay?'Y 在 '+2+' ns 降为 0，在 '+(2+delay)+' ns 回到 1。':'两支同时切换，模型中没有间隙。'}}</div>
</div>
</template>
