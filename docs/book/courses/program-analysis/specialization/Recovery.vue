<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const input=ref(1), mode=ref(1)
const cases=['索引 0','索引 1','越界','两格重合']
const modes=['入口检查','恢复续点','从头重跑','误用新计数']
const trace=computed(()=>{
  const same=input.value===3
  const count=same?0:4
  const before=[0,1,3,0][input.value]
  const i=same?count+1:before
  const miss=i!==0
  const restart=miss && mode.value===2
  const n=count+(restart?2:1)
  const index=same?n:i
  const ticket=miss && (mode.value===3 || restart) ? count+1 : count
  const result=(t:number,j:number)=>j<3 ? String((j+1)*10+t) : '越界'
  return {
    count,before,i,index,n,ticket,
    chosen:mode.value===0 && (same || before!==0) ? '检查失败，入口执行通用版' :
      !miss ? '命中，直接取表中第 0 格' : restart ? '失败，重新进入通用版' :
      mode.value===3 ? '失败，重建了错误的旧值' : '失败，恢复到 lookup',
    emitted:restart?[count,count+1]:[count], reference:result(count,i), actual:result(ticket,index),
    comment: !miss || mode.value<2 ? '与原执行一致。' : restart ?
      '第二次发号已经可见。即使最后同样越界，执行也不同。' :
      i===3 ? '这一例先越界，错误的 ticket 恰好没有用到。换成索引 1 再比较。' : '只发了一次号，最后相加的 ticket 却大了 1。'
  }
})
</script>
<template>
  <StudyFigure label="同一初态下，守卫失败后从哪里继续？">
    <div class="controls"><button v-for="(s,i) in cases" :key="s" :aria-pressed="input===i" @click="input=i">{{s}}</button></div>
    <div class="controls"><button v-for="(s,i) in modes" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
    <div aria-live="polite">
      <div class="sheet">
        <div>入口　计数 {{trace.count}}，索引 {{trace.before}}</div>
        <div>首次发号后　计数 {{trace.count+1}}，读到 {{trace.i}}</div>
        <div class="value">{{trace.chosen}}</div>
        <div>查表时　ticket = {{trace.ticket}}，i = {{trace.index}}</div>
      </div>
      <div class="sheet results">
        <span>观察</span><b>通用版</b><b>当前策略</b>
        <span>结果</span><span>{{trace.reference}}</span><span>{{trace.actual}}</span>
        <span>终态计数</span><span>{{trace.count+1}}</span><span>{{trace.n}}</span>
        <span>输出序列</span><span>[{{trace.count}}]</span><span>[{{trace.emitted.join(', ')}}]</span>
      </div>
      <div class="hint">{{trace.comment}}</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.results{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;text-align:center;margin-top:8px}
</style>
