<script setup>
import { computed,ref } from 'vue'
import '../circuits/circuit.css'
import rows from '../../../../../examples/computer-architecture/processor/results/loop.json'
const trace = rows.map(r=>r.event).filter(e=>e?.status==='commit')
const i = ref(2)
const op = ['addi','beq','lw','add','add','addi','bne','sw','sub','ret']
const current = computed(()=>trace[i.value])
const hex = n=>n.toString(16).padStart(4,'0')
const state = computed(()=>{
  const v = {5:0,6:0,10:8192,11:2}
  for(const e of trace.slice(0,i.value)) if(e.rd) v[e.rd[0]]=e.rd[1]
  return v
})
</script>
<template>
<figure class="ckt">
 <div class="top">按提交序号走一遍 <span class="small">PC 和地址用十六进制</span></div>
 <div class="bar"><button v-for="j in [2,7,6,11]" :key="j" :aria-pressed="i===j" @click="i=j">{{j}} · {{op[(trace[j].pc-4096)/4]}}</button></div>
 <div class="bar"><button :disabled="i===0" @click="i--">上一条</button><input v-model.number="i" aria-label="提交序号" type="range" min="0" max="14"><button :disabled="i===14" @click="i++">下一条</button></div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <div v-for="[n,t] in [[10,'a0'],[11,'a1'],[5,'t0'],[6,'t1']]" :key="n" class="tile" :class="{hot:current.rd?.[0]===n}"><span class="small">{{t}} 旧值</span>{{n===10?hex(state[n]):state[n]}}</div>
 </div>
 <div class="answer" aria-live="polite">
  <b>#{{i}}</b>　<span class="mono">{{hex(current.pc)}}　{{op[(current.pc-4096)/4]}} → {{hex(current.next_pc)}}</span><br>
  <span v-if="current.access">{{current.access.kind==='R'?'读取':'写入'}} [{{hex(current.access.address)}}] 的值 {{current.access.value}}。 </span>
  <span v-if="current.rd">x{{current.rd[0]}} 更新为 {{current.rd[0]===10 && i!==13?'0x'+hex(current.rd[1]):current.rd[1]}}。</span>
  <span v-else-if="current.pc===4120">{{state[11]?'还有剩余，回到加载。':'计数归零，转向存储。'}}</span>
  <span v-else-if="!current.access">{{i===1?'长度非零，顺序执行。':'返回，a0 中留下和。'}}</span>
 </div>
</figure>
</template>
