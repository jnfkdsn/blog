<script setup>
import {computed,ref} from 'vue'
import '../circuits/circuit.css'
const n=ref(2), extra=ref(30)
const models=computed(()=>[
 ['单周期',1,600+extra.value],
 ['五级',5,170+extra.value],
 ['六级',6,160+extra.value]
].map(([name,k,t])=>({name,k,t,time:(k+n.value-1)*t,delay:k*t})))
const longest=computed(()=>Math.max(...models.value.map(m=>m.time)))
</script>
<template>
<figure class="ckt latency">
  <div class="bar"><label>指令数 {{n}}<input type="range" v-model.number="n" min="1" max="60"></label>
    <label>开销 {{extra}} ps<input type="range" v-model.number="extra" min="10" max="90" step="5"></label></div>
  <div v-for="m in models" :key="m.k" class="model">
    <div class="top">{{m.name}} · {{m.k+n-1}} 拍 × {{m.t}} ps <b>{{m.time}} ps</b></div>
    <div class="track"><span :style="{width:100*m.delay/longest+'%'}"/><span :style="{width:100*(m.time-m.delay)/longest+'%'}"/></div>
  </div>
  <figcaption class="small">深色覆盖第一条从进入到完成，浅色是其余指令完成还需要的时间。假设每拍均能接收新指令。</figcaption>
</figure>
</template>
<style scoped>
.model{margin-bottom:14px}
.latency .top{margin-bottom:4px;font-weight:400}
.track{display:flex;overflow:hidden;height:15px;border-radius:4px;background:var(--vp-c-bg)}
.track span{background:var(--sel)}
.track span+span{opacity:.4}
</style>
