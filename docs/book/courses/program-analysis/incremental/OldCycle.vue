<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'

const removed = ref(true)
const clear = ref(false)
const round = ref(0)
function change(drop:boolean, reset:boolean){
  removed.value=drop
  clear.value=reset
  round.value=0
}
const names=['H','K','L','Q']
const first=computed(()=>removed.value ? 1 : 3)
const next=(row:number[])=>[first.value | row[2],row[0],row[1],row[0]]
const facts=computed(()=>{
  let row=names.map(()=>clear.value ? 0 : removed.value ? 3 : 1)
  for(let i=0;i<round.value;i++)row=next(row)
  return row
})
const rhs=computed(()=>next(facts.value))
const stable=computed(()=>facts.value.every((x,i)=>x===rhs.value[i]))
const show=(x:number)=>['∅','{A}','{B}','{A,B}'][x]
</script>

<template>
  <StudyFigure label="编辑入口边后，逐轮检查同一组方程">
    <div class="controls">
      <button :aria-pressed="removed" @click="change(true,clear)">删除 B → H</button>
      <button :aria-pressed="!removed" @click="change(false,clear)">恢复 B → H</button>
    </div>
    <div class="controls">
      <button :aria-pressed="!clear" @click="change(removed,false)">保留旧解</button>
      <button :aria-pressed="clear" @click="change(removed,true)">从空集开始</button>
    </div>
    <div class="sheet mono grid">
      <span>行</span><span>当前</span><span>读入</span><span>重算</span>
      <template v-for="(n,i) in names" :key="n">
        <strong>{{ n }}</strong><b>{{ show(facts[i]) }}</b>
        <span>{{ i===0 ? (removed?'A∪L':'A∪B∪L') : ['','H','K','H'][i] }}</span>
        <span :class="{diff:facts[i]!==rhs[i]}">{{ show(rhs[i]) }}</span>
      </template>
    </div>
    <div class="controls">
      <button :disabled="stable" @click="round++">同步推进一轮</button>
      <button @click="round=0">回到起点</button>
    </div>
    <div aria-live="polite">第 {{ round }} 轮　{{ stable?'方程全部成立':'仍有行发生变化' }}<br>
      <span v-if="stable" class="value">{{ facts[3]===first ? '已得到最小解' : 'B 仍由环内互相引用，解偏大' }}</span>
      <span v-else>下一轮同时换入右栏的值。</span>
    </div>
    <div class="hint">A、B 两行始终分别给出 {A}、{B}。图中用同步轮次看来源，程序用队列。</div>
  </StudyFigure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:.6fr 1fr 1.4fr 1fr;gap:10px 3px;align-items:center;text-align:center}
.diff{color:var(--accent);font-weight:700;border-bottom:2px dotted}
</style>
