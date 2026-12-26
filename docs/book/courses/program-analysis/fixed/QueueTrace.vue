<script setup lang="ts">
import {ref, computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'

const nodes = ['E','H','B','R']
const orders = ['EHBR', 'EBHR', 'HEBR']
const order = ref(orders[0])
const fail=ref(false)
const count=ref(3)
const deps:Record<string,string[]>={E:['H'],H:['B','R'],B:['H'],R:[]}
function rhs(p:string, x:Record<string,string[]>) {
  if(p==='E') return ['n@arg']
  if(p==='H') return Array.from(new Set(['c@H.0',...x.E,...x.B])).sort()
  if(p==='B') return [...x.H.filter(s=>s.startsWith('c')), 'n@B.0']
  return x.H
}
const history=computed(()=>{
  const q=order.value.split('')
  const x:Record<string,string[]>={E:[],H:[],B:[],R:[]}
  const snap=(action:string)=>({action, q:q.slice(),x:{...x}})
  const log=[snap('尚未求值，各块先排一次。')]
  while(q.length){
    const p=q.shift()!
    const v=rhs(p,x)
    const changed=String(v)!==String(x[p])
    x[p]=v
    const added=changed?deps[p].filter(t=>!q.includes(t)&&!(fail.value&&p==='B'&&t==='H')):[]
    q.push(...added)
    const msg=!changed?'结果未变。':fail.value&&p==='B'?'结果改变，故意不通知 H。':added.length?'结果改变，追加 '+added.join('、')+'。':'结果改变，无需追加任务。'
    log.push(snap(p+'　'+msg))
  }
  return log
})
const state=computed(()=>history.value[count.value])
function mode(b:boolean){count.value=0; fail.value=b}
const bad=computed(()=>nodes.filter(p=>String(state.value.x[p])!==String(rhs(p,state.value.x))))
</script>
<template>
  <StudyFigure label="逐块重算 · 队首在左">
    <div class="controls">
      <button :aria-pressed="!fail" @click="mode(false)">正常通知</button>
      <button :aria-pressed="fail" @click="mode(true)">漏掉 B → H</button>
    </div>
    <div class="controls" role="group" aria-label="初始队列">
      <span>初始队列</span>
      <button v-for="o of orders" :key="o" :aria-pressed="o===order" @click="count=0; order=o">{{ o }}</button>
    </div>
    <div class="sheet">
      <div class="line"><b>待算</b><span class="mono">{{state.q.join(' · ')||'空'}}</span></div>
      <div v-for="p of nodes" :key="p" class="line" :class="{value:state.action.startsWith(p)}">
        <b>{{p}} 出口</b>
        <span class="mono">{{state.x[p].join(', ')||'∅'}}</span>
      </div>
    </div>
    <div class="controls">
      <button @click="count=0">重置</button>
      <button :disabled="count===0" @click="count--">上一步</button>
      <button :disabled="!state.q.length" @click="count++">下一步</button>
      <button @click="count=history.length-1">到队空</button>
    </div>
    <div aria-live="polite">
      <div>已重算 {{count}} 次　{{state.action}}</div>
      <div v-if="!state.q.length" class="hint">
        {{bad.length?'逐式复核发现 H 缺少 n@B.0。R 仍与当前的 H 一致。':'逐式复核通过，四个块都满足各自方程。'}}
      </div>
      <div v-else class="hint">下一次读 {{state.q[0]}} 的输入。队空后再用最终表复核。</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.line{display:grid;grid-template-columns:4.1em 1fr;align-items:center;gap:5px;padding:6px}
.line + .line{border-top:1px solid var(--line)}
.line span{overflow-wrap:anywhere}
</style>
