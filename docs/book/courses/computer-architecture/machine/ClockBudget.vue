<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const mem=ref(180),dec=ref(55)
const path=computed(()=>{
 const ctl=200+dec.value
 const addr=Math.max(290,Math.max(220,ctl)+25)+110
 const sub=Math.max(290,ctl)+25+110
 return [
  ['加载',[addr,20,mem.value,25,20]],
  ['存储',[addr,20,mem.value,15,20]],
  ['分支',[sub,20,0,60,20]]
 ].map(([label,segments])=>({label,segments,end:segments.reduce((a,b)=>a+b)}))
})
const slow=computed(()=>Math.max(...path.value.map(o=>o.end)))
</script>
<template>
<figure class="ckt">
 <div class="top">时钟下界 <button @click="mem=180;dec=55">恢复初值</button></div>
 <div class="bar"><label>数据口 <input v-model.number="mem" type="range" min="20" step="5" max="240"> {{mem}} ps</label></div>
 <div class="bar"><label>译　码 <input v-model.number="dec" type="range" min="20" step="5" max="150"> {{dec}} ps</label></div>
 <div v-for="o in path" :key="o.label" class="row">
  <b>{{o.label}}</b><div class="track"><span v-for="(n,i) in o.segments" :key="i" :class="'part'+i" :style="{width:n/8+'%'}" /></div>
  <b :style="{color:o.end===slow?'var(--sel)':'inherit'}">{{o.end}}</b>
 </div>
 <div class="bar small"><span v-for="(name,k) in ['至 ALU 输出','地址检查或判零','数据口','选择或许可','建立']" :key="name"><i :class="'part'+k"/>{{name}}</span></div>
 <div class="answer" aria-live="polite">{{path.filter(o=>o.end===slow).map(o=>o.label).join('、')}}限制时钟。周期至少 {{slow}} ps。<br>地址就绪于 {{path[0].segments[0]}} ps，分支减法就绪于 {{path[2].segments[0]}} ps。</div>
</figure>
</template>
<style scoped>
.row{display:grid;align-items:center;grid-template-columns:2.5em 1fr 3em;gap:7px;margin:10px 0}
.row b:last-child{white-space:nowrap;text-align:right}.track{display:flex;height:16px;background:var(--wire);overflow:hidden;border-radius:4px}
.part0{background:#527baa}.part1{background:#bc8244}.part2{background:#1e9d84}.part3{background:#966cb6}.part4{background:var(--mute)}
i{display:inline-block;margin-right:4px;width:9px;height:9px}
</style>
