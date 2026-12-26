<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const nodes=['Q','H','A','B','L','K']
const deps:Record<string,string[]>={Q:['H'],H:['A','B','L'],A:[],B:[],K:['H'],L:['K']}
const queue=nodes.slice()
const state:Record<string,string>={Q:'',H:'',A:'',B:'',K:'',L:''}
const history=[{q:queue.slice(),state:{...state},n:'',was:'',now:''}]
while(queue.length){
  const n=queue.shift()!
  const bits=new Set<string>(['A','B','K'].includes(n)?[n]:[])
  for(const s of deps[n]) for(const d of state[s]) bits.add(d)
  const was=state[n]
  const now=[...bits].sort().join('')
  state[n]=now
  if(was!==now){
    for(const u of ['A','B','H','K','L','Q']) if(deps[u].includes(n)&&!queue.includes(u)) queue.push(u)
  }
  history.push({q:queue.slice(),state:{...state},n,was,now})
}
const idx=ref(10)
const row=computed(()=>history[idx.value])
const show=(s:string)=>s?'{'+s.split('').join(',')+'}':'∅'
</script>
<template>
  <StudyFigure label="队列里的 Q 何时得到 K 这次写？">
    <div class="controls">
      <button v-for="(i,j) in [0,6,10,history.length-1]" :key="i" :aria-pressed="idx===i" @click="idx=i">{{['初始','首轮','Q 先收到 A、B','稳定'][j]}}</button>
    </div>
    <div class="sheet" aria-live="polite">
      <div>第 {{idx}} 次重算<span v-if="row.n">　{{row.n}}　{{show(row.was)}} → {{show(row.now)}}</span></div>
      <div class="cells">
        <div v-for="n in nodes" :key="n" :class="{active:n===row.n}"><b>{{n}}</b><br/><span class="mono">{{show(row.state[n])}}</span></div>
      </div>
      <div>待处理　<span class="mono">{{row.q.join(' · ')||'空'}}</span></div>
    </div>
    <div class="controls">
      <button :disabled="idx===0" @click="idx--">上一步</button>
      <button :disabled="idx===history.length-1" @click="idx++">下一步</button>
    </div>
    <div class="hint">A、B、K 各生成自己的名字。K 还接收 H 的旧来源。队首在左边，队内不重复登记。</div>
  </StudyFigure>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin:12px 0}
.cells>div{padding:5px 0;border:1px solid var(--line);border-radius:8px;text-align:center}
</style>
