<script setup>
import {computed,ref} from 'vue'
import {traces,event,hex,action} from './trace.js'
import '../circuits/circuit.css'
const time=ref(10)
const log=traces.sum
const row=computed(()=>log[time.value-1])
function state(at) {
 const s={count:0,pc:4096,5:0,6:0,10:8192,11:2,mem:'ffffffff'}
 for(const {event:e} of log.slice(0,at)) {
   if(e?.status!=='commit')continue
   s.count++
   s.pc=e.next_pc
   if(e.rd)s[e.rd[0]]=e.rd[1]
   if(e.access?.kind==='W')s.mem=hex(e.access.value).padStart(8,'0')
 }
 return s
}
const summary=computed(()=>{
 const r=row.value, e=r.event
 return e?.rd?.[0]===10?r.slots[4]+' 号提交，PC → '+hex(e.next_pc)+'，a0 ← '+hex(e.rd[1]):event(r)
})
const fields=computed(()=>{
 const a=state(time.value-1),b=state(time.value)
 return [['提交数','count'],['下一 PC','pc'],['a0',10],['t0',5],['t1',6],['a1',11],['[2300]','mem']].map(([label,k])=>{
   const read=s=>k==='pc'||k===10?hex(s[k]):s[k]
   return [label,read(a),read(b)]
 })
})
</script>
<template>
<figure class="ckt prefix">
 <div class="bar"><label>第 {{time}} 拍<input type="range" v-model.number="time" min="1" :max="log.length" aria-label="求和流水拍号"></label>
 <button :disabled="time===1" @click="time--">前一拍</button><button :disabled="time===log.length" @click="time++">后一拍</button></div>
 <div class="bar"><button v-for="[i,b] in [[10,'改取'],[12,'分支提交'],[21,'写内存'],[23,'返回']]" :key="i" :aria-pressed="time===i" @click="time=i">{{b}}</button></div>
 <div class="top"><span>沿前 F　{{row.pcs[0]==null?'空':hex(row.pcs[0])}}</span><span>{{action(row)}}</span></div>
 <div class="grid">
 <small>架构状态</small><small>沿前</small><small>沿后</small>
 <template v-for="[name,a,b] in fields" :key="name">
 <span class="tile">{{name}}</span><span class="tile">{{a}}</span><span class="tile" :class="{hot:a!==b}">{{b}}</span>
 </template>
 </div>
 <div class="answer" aria-live="polite">W　{{summary}}</div>
 <div class="small">PC、a0 和内存字以十六进制显示。只列部分状态，t0 与 t1 的初值均为 0。</div>
</figure>
</template>
<style scoped>
.prefix .grid{grid-template-columns:repeat(3,minmax(0,1fr))}
.prefix .tile.hot{font-weight:700}
</style>
