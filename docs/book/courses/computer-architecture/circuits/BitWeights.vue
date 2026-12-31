<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const x=ref(13)
const bits=[8,4,2,1]
const s=computed(()=>x.value-(x.value>=8?16:0))
</script>
<template>
<div class="ckt">
  <div class="top">四位整数 <button @click="x=13">恢复 1101</button></div>
  <div class="grid" style="grid-template-columns:4.4em repeat(4,1fr)">
    <span class="small">点位翻转</span><button v-for="(b,i) in bits" :key="b" :aria-label="'第 '+(3-i)+' 位，当前为 '+Number(!!(x&b))" :aria-pressed="!!(x&b)" @click="x=x^b">{{ x&b?1:0 }}</button>
    <template v-for="signed in [false,true]" :key="String(signed)">
      <span>{{signed?'补码':'无符号'}}</span>
      <span v-for="b in bits" :key="b" class="tile" :class="{hot:x&b}">{{ x&b ? (signed && b===8 ? -8 : b) : 0 }}</span>
    </template>
  </div>
  <div class="answer" aria-live="polite">无符号值 {{x}}　补码值 {{s}}<br><span class="small">{{x>=8?'最高位有贡献，两个值相差 16。':'最高位是 0，两行贡献相同。'}}</span></div>
  <div class="bar" style="margin:12px 0 0"><button @click="x=7">0111</button><button @click="x=8">1000</button><button @click="x=(-x)&15">取反再加一</button><button @click="x=(x+1)&15">加一</button></div>
</div>
</template>
