<script setup>
import {computed,ref} from 'vue'
import {traces,action,event} from './trace.js'
import '../circuits/circuit.css'
const modes=[['sum','独立端口',8],['shared','共享端口',22],['slow','等待 2、1 拍',7]]
const mode=ref(0), time=ref(8)
const commit=r=>r.event?.status==='commit'
const items=computed(()=>{
  const runs=traces[modes[mode.value][0]]
  const end=runs.filter(commit).at(-1).cycle
  return runs.slice(0,end)
})
const here=computed(()=>items.value[time.value-1])
const holes=computed(()=>items.value.filter(r=>r.cycle>4&&!commit(r)))
function choose(i){mode.value=i;time.value=modes[i][2]}
</script>
<template>
<figure class="ckt bill">
 <div class="bar"><button v-for="(m,i) in modes" :key="m[0]" :aria-pressed="mode===i" @click="choose(i)">{{m[1]}}</button></div>
 <div class="small">上排数字为拍号，下排为 W 中提交的动态编号。点选任一拍查看同拍控制。</div>
 <div class="grid">
   <button v-for="r in items" :key="r.cycle" :aria-pressed="time===r.cycle" :aria-label="'第 '+r.cycle+' 拍，'+event(r)" @click="time=r.cycle" :class="{gap:r.cycle>4&&!commit(r)}">
     <small>{{r.cycle}}</small><b>{{r.cycle<5?'·':r.slots[4]??'空'}}</b>
   </button>
 </div>
 <b>{{items.length}} 拍 = 4 拍填充 + {{items.filter(commit).length}} 次提交 + {{holes.length}} 个空拍</b>
 <div class="answer" aria-live="polite">第 {{time}} 拍　{{event(here)}}<br>同拍控制　{{action(here)}}<div class="small">这一拍的控制决定下一拍的各级内容。W 现在是否为空要向前追溯。</div></div>
</figure>
</template>
<style scoped>
.bill .grid{grid-template-columns:repeat(8,1fr);margin:10px 0}
.bill .grid button{display:grid;padding:3px 0;justify-content:center}
.bill small{color:var(--mute);font-size:12px;line-height:1.5}
.bill .gap b{color:var(--vp-c-warning-1)}
.bill .grid button[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--sel)}
</style>
