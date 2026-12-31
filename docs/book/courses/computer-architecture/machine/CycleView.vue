<script setup>
import { computed,ref } from 'vue'
import '../circuits/circuit.css'
import rows from '../../../../../examples/computer-architecture/processor/results/loop.json'
const seq=ref(2),at=ref(6)
const trace=computed(()=>rows.filter(r=>r.seq===seq.value))
const now=computed(()=>trace.value[at.value])
const done=computed(()=>trace.value[7].event)
const old=computed(()=>seq.value===2?0:3)
</script>
<template>
<figure class="ckt">
 <div class="bar"><button v-for="i in [2,7]" :key="i" :aria-pressed="i===seq" @click="seq=i">LW · 序号 {{i}}</button></div>
 <div class="grid" style="grid-template-columns:repeat(8,1fr)">
  <button v-for="(r,i) in trace" :key="i" :aria-pressed="i===at" @click="at=i">{{r.cycle}}<br>{{r.phase}}</button>
 </div>
 <div class="small" style="margin:12px 0">点选上升沿。下列数值只取这一拍有效的信号。</div>
 <div class="two">
  <div class="tile">沿前 · {{now.phase}} / PC 1008<br>x6 = {{old}}</div>
  <div class="tile hot">沿后 · {{rows[now.cycle].phase}} / PC {{rows[now.cycle].pc.toString(16)}}<br>x6 = {{now.event?done.rd[1]:old}}</div>
 </div>
 <div class="answer" aria-live="polite">
  <template v-if="now.pins">地址 {{now.pins.address.toString(16)}} · req {{+now.pins.req}} · grant {{+now.pins.grant}} · reply {{+now.pins.reply}}<br>{{now.pins.reply?'读到 '+now.pins.read+'，送入内部 value。':now.pins.grant?'请求被接收，下一拍撤下 req。':'等待允许接收，地址不变。'}}</template>
  <template v-else>{{({F:'把指令字装入 IR。',D:'锁存旧的基址与顺序 PC。',X:'地址相加，通过检查后锁存地址。',W:'沿前 write_reg 为 1。把 value 写入 x6，PC 前进。'})[now.phase]}}</template>
 </div>
</figure>
</template>
