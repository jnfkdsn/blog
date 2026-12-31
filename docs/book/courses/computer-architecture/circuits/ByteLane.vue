<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const mem=['34','12','00','80','56','78','ab','cd']
const start=ref(0),little=ref(true)
const order=computed(()=>[0,1,2,3].map(i=>start.value+(little.value?3-i:i)))
</script>
<template>
<div class="ckt">
 <div class="top">从八个字节选出一个字 <span class="small">地址与内容均用十六进制</span></div>
 <div class="bar"><label>起点 0x200{{start}}<input aria-label="首地址偏移" type="range" min="0" max="4" v-model.number="start"></label>
  <button v-for="b in [true,false]" :key="String(b)" :aria-pressed="little===b" @click="little=b">{{b?'小端':'大端'}}</button></div>
 <div class="small">地址从 0x2000 起，标出末位</div>
 <div class="grid" style="grid-template-columns:repeat(8,1fr)">
   <div v-for="(m,i) in mem" :key="i"><span class="small">{{i}}</span><div class="tile" :class="{hot:order.includes(i)}">{{m}}</div></div>
 </div>
 <div class="small" style="margin-top:12px">按位权排好，从高位到低位</div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
   <div v-for="(i,j) in order" :key="i" class="tile hot"><b>{{mem[i]}}</b><span class="small">200{{i}}<br>× 256<sup>{{3-j}}</sup></span></div>
 </div>
 <div class="answer" aria-live="polite">0x{{order.map(i=>mem[i]).join('')}} · {{start%4?'跨两个对齐字，教学机拒绝这次整字读':'四字节对齐'}}</div>
</div>
</template>
