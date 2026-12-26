<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import { ref,computed } from 'vue'
const step=ref(2), k=ref(2)
type Key='x'|'bit'|'next'
// Compute the best individual bits by enumerating each mask, independently
// of the carry implementation in joins.py.
function mask(xs:number[]){
  if(!xs.length) return '⊥'
  return Array.from({length:8},(_,j)=>{
    const digits=new Set(xs.map(n=>(n>>(7-j))&1))
    return digits.size===1?String([...digits][0]):'?'
  }).join('')
}
function expand(s:string){
  if(s==='⊥')return []
  let xs=[0]
  for(const bit of s) xs=xs.flatMap(n=>bit==='?'?[2*n,2*n+1]:[2*n+Number(bit)])
  return xs
}
const keys:Key[]=['x','bit','next']
const trace=computed(()=>{
  const v={x:'⊥',bit:'⊥',next:'⊥'}, q:Key[]=['x']
  const snap=(note:string)=>({v:{...v},q:q.join(' → '),note})
  const out=[snap('入口给出 7 和 9，尚未处理。')]
  while(q.length){
    const key=q.shift()!
    const ns=key==='x'?[7,9,...expand(v.next)]:expand(v.x).map(n=>key==='bit'?n&1:(n+step.value)%256)
    const old=v[key]
    v[key]=mask(ns)
    const users:Key[]=key==='x'?['bit','next']:key==='next'?['x']:[]
    if(old!==v[key]) for(const u of users) if(!q.includes(u)) q.push(u)
    out.push(snap(key+' 从 '+old+(old===v[key]?' 重算，结果不变。':' 变为 '+v[key]+'。')))
  }
  return out
})
const f=computed(()=>trace.value[k.value])
</script>
<template>
  <StudyFigure label="工作队列里的每一次重算">
    <div class="controls">
      <button v-for="d in [2,1]" :key="d" :aria-pressed="step===d" @click="step=d;k=2">每轮加 {{d}}</button>
      <span>出队 {{k}} / {{trace.length-1}} 次</span>
    </div>
    <div class="sheet" aria-live="polite">
      <div v-for="(name,j) in keys" :key="name" class="fact" :class="{value:f.note.startsWith(name)}">
        <span>{{['x 合流','bit 取低位','next 加法'][j]}}</span><span class="mono">{{f.v[name]}}</span>
      </div>
      <div class="note">{{f.note}}</div>
      队列　<span class="mono">{{f.q||'空，已稳定'}}</span>
    </div>
    <div class="controls">
      <button :disabled="!k" @click="k=0">初始</button>
      <button :disabled="!k" @click="k--">上一步</button>
      <button :disabled="k+1===trace.length" @click="k++">下一步</button>
      <button :disabled="k+1===trace.length" @click="k=trace.length-1">到稳定</button>
    </div>
    <div class="hint">出队次数是分析器做的工作。程序执行几轮由调用者决定。⊥ 表示还没有收到任何值。</div>
  </StudyFigure>
</template>
<style scoped>
.fact{display:flex;justify-content:space-between;border-bottom:1px solid var(--line);padding:6px}.fact span:last-child{letter-spacing:.12em}
.note{overflow-wrap:anywhere;min-height:3.4em;padding-top:8px}
</style>
