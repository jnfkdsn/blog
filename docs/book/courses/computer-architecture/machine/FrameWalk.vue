<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const pos=ref(6)
const ops=['addi sp, sp, −16','sw ra, 12(sp)','sw a0, 8(sp)','jal ra, twice','add a0, a0, a0','ret','lw t0, 8(sp)','add a0, a0, t0','lw ra, 12(sp)','addi sp, sp, 16','ret']
const pcs=['1000','1004','1008','100c','1024','1028','1010','1014','1018','101c','1020','1800']
const active=computed(()=>pos.value>=1 && pos.value<10)
const regs=computed(()=>[pcs[pos.value],active.value?'8ff0':'9000',pos.value>=4&&pos.value<9?'1010':'1800',pos.value>=8?21:pos.value>=5?14:7,pos.value>=7?7:0])
</script>
<template>
<figure class="ckt">
 <div class="bar"><button v-for="[i,name] in [[3,'调用前'],[6,'内层返回'],[11,'外层返回']]" :key="i" :aria-pressed="pos===i" @click="pos=i">{{name}}</button></div>
 <div class="bar"><label>已完成 {{pos}} / 11 条<input v-model.number="pos" type="range" min="0" max="11" aria-label="已完成条数"></label></div>
 <div class="grid" style="grid-template-columns:repeat(5,1fr)">
  <div v-for="(v,j) in regs" :key="j" class="tile"><span class="small">{{['PC','sp','ra','a0','t0'][j]}}</span>{{v}}</div>
 </div>
 <div class="small" style="margin:10px 0">地址按十六进制。a0、t0 与保存的参数按十进制。</div>
 <div class="grid memory" :class="{released:!active}">
  <span>8ffc</span><div class="tile" :class="{hot:active&&pos>=2}">{{pos>=2?'1800 · 旧 ra':'0'}}</div>
  <span>8ff8</span><div class="tile" :class="{hot:active&&pos>=3}">{{pos>=3?'7 · 旧 a0':'0'}}</div>
  <span>8ff0</span><div class="tile">空余 8 字节</div>
 </div>
 <div class="answer" aria-live="polite">{{active?'栈帧仍在使用。':pos?'栈帧已释放，旧字节还在。':'尚未分配栈帧。'}}<br>{{pos===11?'返回到 1800。':'下一条 '+ops[pos]}}</div>
</figure>
</template>
<style scoped>
.memory{grid-template-columns:1fr 3fr;align-items:center;border-left:3px solid var(--sel)}
.memory.released{border-color:var(--wire);color:var(--mute)}
</style>
