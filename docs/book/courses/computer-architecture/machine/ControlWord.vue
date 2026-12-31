<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const v=ref(0)
const ops=[
 ['SW','sw ra, 12(sp)','8ff0','1800','0c','8ffc','写入 1800','关闭','地址加十进制 12，写口却要用 ra。x12 没有写使能。'],
 ['LW','lw t1, 0(a0)','2000','0000','0','2000','读出 3','x6 ← 3','由返回数据写 x6。地址只是中间量。'],
 ['ADD','add t0, t0, t1','0003','0005','B','0008','关闭','x5 ← 8','第二个读口的值参加相加，写回选择 ALU。'],
 ['LW x0','lw zero, 0(a0)','2000','0000','0','2000','读出 3','关闭','数据访问仍然有效。x0 禁止写入。']
]
const r=computed(()=>ops[v.value])
</script>
<template>
<figure class="ckt">
 <div class="bar"><button v-for="(o,i) in ops" :key="o[0]" :aria-pressed="v===i" @click="v=i">{{o[0]}}</button></div>
 <div class="top mono">{{r[1]}} <span class="small">端口值用十六进制</span></div>
 <div class="grid" style="grid-template-columns:1fr 1fr">
  <div class="tile">A · {{r[2]}}</div><div class="tile" :class="{hot:v===0||v===2}">B · {{r[3]}}</div>
  <div class="tile span">ALU　A + {{r[4]==='B'?'B':'立即数 '+r[4]}} → {{r[5]}}</div>
  <div class="tile" :class="{hot:v!==2}"><span class="small">数据口</span>{{r[6]}}</div>
  <div class="tile" :class="{hot:v===1||v===2}"><span class="small">寄存器写口</span>{{r[7]}}</div>
 </div>
 <div class="answer" aria-live="polite">{{r[8]}}</div>
</figure>
</template>
<style scoped>.span{grid-column:1/-1}</style>
