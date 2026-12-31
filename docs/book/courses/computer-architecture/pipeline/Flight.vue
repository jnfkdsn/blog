<script setup>
import {ref, computed} from 'vue'
import {traces, stages, hex, src, event, action} from './trace.js'
import '../circuits/circuit.css'
const props=defineProps({scene:String})
// Windows retain the actual cycle and fetch IDs, including gaps from wrong paths.
const plans={
  start:[['sum',1,5,5,'求和的前五拍']],
  loads:[['sum',4,9,5,'无等待'],['slow',4,11,7,'等 2、1 拍']],
  redirect:[['sum',8,14,10,'第一次 BNE'],['sum',16,21,18,'第二次 BNE']],
  marker:[['sum',19,26,21,'返回与结束']],
  reload:[['reload',3,9,5,'先写后读']],
  clash:[['clash',5,9,8,'存储成功'],['fault',5,9,8,'存储失败']],
  fault:[['pairFail',4,8,7,'原顺序'],['earlyFail',3,6,5,'加载提前']]
}
const variants=plans[props.scene]
const opt=ref(0), point=ref(variants[0][3])
function choose(i) {
  opt.value=i
  point.value=variants[i][3]
}
const data=computed(()=>{
  const [name,first,last]=variants[opt.value]
  return traces[name].slice(first-1,last)
})
const rows=computed(()=>{
  const ids=new Map()
  for(const r of data.value)
    r.slots.forEach((id,k)=>{if(id)ids.set(id,r.pcs[k])})
  return Array.from(ids,([id,pc])=>({id,pc})).sort((a,b)=>a.id-b.id)
})
const t=computed(()=>data.value.find(r=>r.cycle===point.value))
</script>
<template>
<figure class="ckt flight">
  <div class="bar">
    <template v-if="variants.length>1"><button v-for="(a,i) in variants" :key="a[0]+a[1]" :aria-pressed="opt===i" @click="choose(i)">{{a[4]}}</button></template>
    <b v-else>{{variants[0][4]}}</b>
    <span class="small">点选拍号，按列读沿前状态</span>
  </div>
  <div class="timeline" :style="{gridTemplateColumns:'5.1em repeat('+data.length+',minmax(0,1fr))'}">
    <small>号 · PC</small>
    <button v-for="r in data" :key="r.cycle" :aria-label="'第 '+r.cycle+' 拍'" :aria-pressed="point===r.cycle" @click="point=r.cycle">{{r.cycle}}</button>
    <template v-for="{id,pc} in rows" :key="id">
      <span class="mono label">{{id}}·{{hex(pc)}}</span>
      <div v-for="r in data" :key="r.cycle" :class="{now:r.cycle===point,has:r.slots.includes(id),hold:scene!=='start'&&r.hold.includes(id),kill:r.kill.includes(id)}">{{stages[r.slots.indexOf(id)]}}</div>
    </template>
  </div>
  <div class="small">空白表示未占级。{{scene==='start'?'同一行追一条指令。':'底线表示保留，划去表示取消。'}}地址用十六进制，寄存器值用十进制。</div>
  <div class="answer" aria-live="polite">
    <b>第 {{point}} 拍</b>　{{scene==='start'?(point===5?'前五条各占一级':'正在填充'):action(t)}}
    <template v-if="scene!=='start'">
      <div v-if="t.sources.length">X　{{t.sources.map(src).join('，')}}</div>
      <div v-if="t.target!=null">X 提议　{{hex(t.target)}}</div>
      <div v-if="t.pins">M　事务 {{t.pins.tx}} · {{t.pins.write?'写':'读'}} {{hex(t.pins.address)}} · {{t.pins.error?'失败':t.pins.reply?'成功回应':t.pins.grant?'本拍接受':t.pins.req?'尚未接受':'等待回应'}}</div>
    </template>
    <div>W　{{event(t)}}</div>
  </div>
</figure>
</template>
<style scoped>
.timeline{display:grid;gap:3px;align-items:stretch;text-align:center;font-variant-numeric:tabular-nums;margin-bottom:10px}
.timeline button{padding:3px 0;min-width:0}
.timeline>div,.timeline>span,.timeline>small{display:grid;place-items:center;min-height:27px;border-radius:4px}
.timeline .label{font-size:13px;background:var(--vp-c-bg)}
.timeline .has{background:var(--tint);font-weight:600}
.timeline .now{outline:1px solid var(--sel)}
.timeline .now.has{color:var(--vp-c-bg);background:var(--sel)}
.timeline .hold{text-decoration:underline 2px;text-underline-offset:3px}
.timeline .kill,.timeline .now.kill{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1);text-decoration:line-through 2px}
@media(max-width:520px){.timeline{font-size:12px;gap:2px}.timeline .label{font-size:12px}}
</style>
