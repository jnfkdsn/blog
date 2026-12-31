<script setup>
import {computed,ref} from 'vue'
import data from './samples.js'
import '../circuits/circuit.css'
const mode=ref('two'), selected=ref(2)
const table=computed(()=>data.banks[mode.value])
const detail=computed(()=>table.value.fills[selected.value])
const label={closed:'原先关闭',hit:'行命中',conflict:'行冲突'}
const area=(a,b)=>({left:(a*2.5)+'%',width:((b-a)*2.5)+'%'})
</script>
<template>
<figure class="ckt banks">
  <div class="top">选择返回通道数与每通道存储体数</div>
  <div class="bar">
    <button v-for="(name,k) in {one:'1 × 1',two:'1 × 2',parallel:'2 × 2'}" :key="k" :aria-pressed="mode===k" @click="mode=k">{{name}}</button>
  </div>
  <div class="legend small"><b>准备</b> · 斜线等通道 · <strong>传送</strong> · 点击一行看时刻</div>
  <div class="frame">
    <div class="ruler"><span v-for="n in [0,10,20,30,40]" :key="n">{{n}}</span></div>
    <button v-for="(m,i) in table.fills" :key="m.line" :aria-pressed="selected===i" @click="selected=i">
      <span>块 {{m.line}}</span>
      <span class="lane">
        <i :style="area(m.start,m.ready)"></i>
        <i class="wait" :style="area(m.ready,m.send)"></i>
        <i class="send" :style="area(m.send,m.done)"></i>
      </span>
    </button>
  </div>
  <div class="answer" aria-live="polite">
    块 {{detail.line}} → 通道 {{detail.channel}}、存储体 {{detail.bank}}、行 {{detail.row}}。{{label[detail.path]}}。<br>
    {{detail.enter}} 接纳，{{detail.start}} 开始准备，{{detail.ready}} 就绪，{{detail.send}} 开始传，{{detail.done}} 收齐。整批到 {{table.done}} 结束。
  </div>
</figure>
</template>
<style scoped>
.frame button{width:100%;display:grid;grid-template-columns:3.3em 1fr;align-items:center;padding:4px;margin-bottom:5px}
.ruler{display:flex;justify-content:space-between;margin:8px 1px 3px 3.8em;font-size:12px;color:var(--mute)}
.lane{height:17px;position:relative;background:repeating-linear-gradient(90deg,var(--wire) 0 1px,transparent 1px 25%)}
.lane i{position:absolute;top:0;bottom:0;background:#bc7937}
.legend b{color:var(--ink);border-bottom:3px solid #bc7937}.legend strong{color:var(--ink);border-bottom:3px solid var(--sel)}
.lane .send{background:var(--sel)}
.lane .wait{background:repeating-linear-gradient(45deg,transparent 0 2px,var(--mute) 2px 3px)}
</style>
