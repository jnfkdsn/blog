<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const broad=ref(true),extra=ref(false),audit=ref(false)
const times={'000':56710,'001':75559.4,'010':45643,'011':52528,'100':86445.6,'101':64818.6,'110':63204.4,'111':55249.6}
const pilot={'000':275084,'001':375106,'010':227884,'011':322577,'100':429267,'101':317871,'110':333961,'111':315077}
const best=(codes,table)=>codes.reduce((a,b)=>table[a]<=table[b]?a:b)
const stats=computed(()=>{
 const r=Object.keys(times).filter(c=>broad.value||c[1]==='0')
 const s=broad.value?['000','011','110']:['000','100','001']
 if(extra.value)s.push(broad.value?'010':'101')
 const winners=[best(Object.keys(times),times),best(r,times),best(s,times),best(s,audit.value?times:pilot)]
 const v=winners.map(c=>times[c])
 return {s,winners,gaps:v.slice(1).map((n,i)=>n-v[i])}
})
</script>
<template>
 <Diagram title="换一次选择规则，哪段差距会消失？">
  <div class="switches">
   <button v-for="b in [false,true]" :key="String(b)" :aria-pressed="b===broad" @click="broad=b">{{b?'两种布局':'只按行'}}</button>
  </div>
  <div class="switches">
   <button :aria-pressed="audit" @click="audit=!audit">按复查数据重排</button>
   <button :aria-pressed="extra" @click="extra=!extra">加试 {{broad?'010':'101'}}</button>
  </div>
  <div class="sub">实际比较　{{stats.s.join(' / ')}}</div>
  <div class="boxes" style="--cols:4">
   <div v-for="(c,i) in stats.winners" :key="i" class="node" :class="{now:i===3}">
     <span class="sub">{{['U 最快','R 最快','S 最快','交付 q'][i]}}</span>{{c}}
   </div>
  </div>
  <div v-for="(v,i) in stats.gaps" :key="i" class="row">
   <strong>{{['表示','搜索','选择'][i]}}</strong>
   <div>{{(v/1000).toFixed(3)}} μs<div class="track"><i class="first" :style="{width:v/11067*100+'%'}"></i></div></div>
  </div>
  <div class="note" aria-live="polite">总差距 {{(stats.gaps.reduce((a,b)=>a+b,0)/1000).toFixed(3)}} μs。{{audit||extra?'这里借用完整记录推演另一种决策。':'依据原始试跑选择。'}}</div>
 </Diagram>
</template>
