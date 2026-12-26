<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const inputs: Record<string,(string|number)[]> = {a:[2,3], b:['a',1], c:['a',4], d:['b','c']}
const names=Object.keys(inputs)
const orders=['abcd','dbca']
const start=ref('abcd'), step=ref(2)
const records=computed(()=>{
  const q=start.value.split('')
  const vals:Record<string,number>={}
  const snapshot=(task:string, msg:string)=>({task,msg,q:q.join(' → '),vals:{...vals}})
  const states=[snapshot('', '四条定义都要先算一次。')]
  while(q.length){
    const task=q.shift()!
    const [x,y]=inputs[task].map(a=>typeof a==='string'?vals[a]:a)
    let msg=task+' 等待操作数。'
    if(x!==undefined && y!==undefined){
      vals[task]=x+y
      const users=names.filter(v=>inputs[v].includes(task))
      const notice=users.map(v=>{
        if(q.includes(v))return v+' 已在队中'
        q.push(v)
        return '追加 '+v
      })
      msg=task+' 得到 '+(x+y)+'。'+(users.length ? notice.join('，')+'。':'没有使用者。')
    }
    states.push(snapshot(task,msg))
  }
  return states
})
const s=computed(()=>records.value[step.value])
</script>
<template>
  <StudyFigure label="同一张使用表，改变初始队列">
    <div class="controls">
      <button v-for="o in orders" :key="o" :aria-pressed="start===o" @click="step=0;start=o">{{ o==='abcd'?'从 a 开始':'从 d 开始' }}</button>
    </div>
    <div class="sheet">
      <div v-for="n in names" :key="n" class="task" :class="{active:s.task===n}">
        <span class="mono">{{n}} = {{inputs[n].join(' + ')}}</span>
        <b>{{s.vals[n] ?? '⊥'}}</b>
        <span>{{names.filter(v=>inputs[v].includes(n)).join('、') || '无'}}</span>
      </div>
    </div>
    <div class="hint">每行依次列出定义、当前值，以及直接读取它的定义。</div>
    <div class="controls">
      <button :disabled="!step" @click="step--">上一步</button>
      <button :disabled="step===records.length-1" @click="step++">下一步</button>
      <button @click="step=records.length-1">到队空</button>
    </div>
    <div aria-live="polite">已求值 {{step}} 次　{{s.msg}}<br>等待队列　{{s.q || '空'}}</div>
  </StudyFigure>
</template>
<style scoped>
.task{display:grid;grid-template-columns:1.4fr .6fr 1fr;align-items:center;gap:4px;padding:6px;border-radius:6px}
</style>
