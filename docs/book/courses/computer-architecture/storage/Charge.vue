<script setup>
import {computed,ref} from 'vue'
import '../circuits/circuit.css'
const bit=ref(1),ratio=ref(9)
const v=computed(()=>.5+(bit.value-.5)/(1+ratio.value))
const phases=computed(()=>[['接通前',bit.value,.5],['共享后',v.value,v.value],['放大并恢复',bit.value,bit.value],['关行后预充',bit.value,.5]])
</script>
<template>
<figure class="ckt charge">
  <div class="top">电压随一次读操作的变化 <small>高电平记作 1</small></div>
  <div class="bar"><button v-for="b in [0,1]" :key="b" :aria-pressed="bit===b" @click="bit=b">存 {{b}}</button>
    <label>位线电容是单元的 {{ratio}} 倍<input v-model.number="ratio" type="range" min="1" max="29" step="2"></label></div>
  <div class="chart">
    <div v-for="[phase,cell,wire] in phases" :key="phase">
      <div class="tracks"><div v-for="(value,i) in [cell,wire]" :key="i"><i :style="{height:value*100+'%'}"></i></div></div>
      <div class="values"><b>{{cell.toFixed(3)}}</b> <span>{{wire.toFixed(3)}}</span></div>
      <small>{{phase}}</small>
    </div>
  </div>
  <div class="answer">每组左边为单元，右边为位线。虚线是 0.5。感应电路要分辨的电压差为高电平的 {{(Math.abs(v-.5)*100).toFixed(2)}}%。</div>
</figure>
</template>
<style scoped>
.chart{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;text-align:center}
.tracks{position:relative;display:flex;gap:3px;justify-content:center}
.tracks>div{height:110px;width:26%;background:var(--vp-c-bg);border-bottom:1px solid var(--wire);display:flex;align-items:end}
.tracks:after{position:absolute;top:50%;content:'';width:100%;border-top:1px dashed var(--mute)}
.tracks i{display:block;background:var(--sel);width:100%}
.tracks div+div i{background:#c68a45}
.values{font-size:12px;margin:5px 0;display:flex;flex-wrap:wrap;justify-content:center;gap:0 6px}
.values b{color:var(--sel)}
</style>
