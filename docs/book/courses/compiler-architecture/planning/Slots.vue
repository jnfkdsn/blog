<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const qFirst=ref(false),keep=ref(false)
const extra=computed(()=>qFirst.value||keep.value)
const states=computed(()=>[
  ['H','空','空'],
  qFirst.value?['H','空','Q']:['H','P','空'],
  extra.value?[keep.value?'H':'可还','P','Q']:['Q','P','空'],
  extra.value?[keep.value?'H':'可还','R','可还']:['可还','R','空']
])
</script>

<template>
  <Panel title="矩阵槽在三次调用之间怎样交接">
    <div class="switches">
      <button :aria-pressed="!qFirst" @click="qFirst=false">先算 P</button>
      <button :aria-pressed="qFirst" @click="qFirst=true">先算 Q</button>
      <button :aria-pressed="keep" @click="keep=!keep">{{keep?'返回 R 和 H':'只返回 R'}}</button>
    </div>
    <div class="boxes" style="--cols:4">
      <span>完成</span><span v-for="n in 3" :key="n">槽 {{n-1}}</span>
      <template v-for="(row,i) in states" :key="i">
        <b>{{(qFirst?'HQPR':'HPQR')[i]}}</b>
        <span v-for="(v,j) in row" :key="j" class="node" :class="{now:v===(qFirst?'HQPR':'HPQR')[i],faint:v==='空'||v==='可还'}">{{!extra&&j===2?'—':v}}</span>
      </template>
    </div>
    <div class="note" aria-live="polite">峰值 {{extra?3:2}}S。{{keep?'H 要单独交付，不能改写。':qFirst?'做 P 时，H 还在读，Q 也必须保留。':'逐点操作把 0 号槽的 H 换成 Q。'}}</div>
    <div class="sub">每行是调用完成后的内容。已可归还的输入在刚刚结束的调用中仍占空间。</div>
  </Panel>
</template>
