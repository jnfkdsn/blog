<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const list = [
 ['LW','00052303','lw t1, 0(a0)','读 x10 作地址，内存的值写入 x6。高十二位合成偏移。'],
 ['ADD','006282b3','add t0, t0, t1','从 x5 和 x6 取值。两数之和送到 x5。'],
 ['SUB','406282b3','sub t0, t0, t1','字段位置都没变。第 30 位从 0 变成 1，现在用 x5 减 x6。'],
 ['SW','00112623','sw ra, 12(sp)','两个源仍在原位。偏移占用了目的编号的位置，不写 x12。']
]
const i=ref(0)
const data=computed(()=>{
 const bits=parseInt(list[i.value][1],16).toString(2).padStart(32,'0')
 return [[31,25,i.value===0?'偏移高':i.value===3?'偏移高':'funct7'],[24,20,i.value===0?'偏移低':'rs2'],[19,15,'rs1'],[14,12,'功能'],[11,7,i.value===3?'偏移低':'rd'],[6,0,'操作码']].map(([h,l,n])=>({range:h+'…'+l,n,b:bits.slice(31-h,32-l)}))
})
</script>
<template>
<figure class="ckt">
 <div class="bar"><button v-for="([name],j) in list" :key="name" :aria-pressed="j===i" @click="i=j">{{name}}</button></div>
 <div class="top mono">{{list[i][1]}}　{{list[i][2]}}</div>
 <div class="grid fields"><div v-for="d in data" :key="d.range" class="tile" :class="{hot:['rs1','rs2','rd'].includes(d.n)}"><span class="small">{{d.range}}</span><b>{{d.b}}</b>{{d.n}}</div></div>
 <div class="answer" aria-live="polite">{{list[i][3]}}</div>
</figure>
</template>
<style scoped>
.fields{grid-template-columns:8fr 6fr 6fr 5fr 6fr 8fr;font-size:13px}
@media(max-width:670px){.fields{grid-template-columns:repeat(3,1fr)}}
</style>
