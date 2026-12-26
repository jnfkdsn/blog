<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'

const mode=ref(0)
const which=ref(1)
const rows=computed(()=>{
  const reachable=which.value===0 || mode.value!==2
  const returns=mode.value!==2
  const second=which.value===1
  const labels=second ? ['Λ','a','b','raw'] : ['Λ','b','raw']
  return [
    ['调用前',reachable ? labels.join('  ') : '未到达'],
    ['进入 relay',!reachable ? '—' : second ? 'Λ' : 'Λ  p'],
    ['本次可达出口',!returns ? '—' : second && !mode.value ? 'Λ' : 'Λ  ret'],
    ['经返回表',!returns ? '—' : second ? (mode.value===1 ? 'Λ  b' : 'Λ') : 'Λ  a'],
    ['经旁路',!returns ? '—' : second ? 'Λ  a  raw' : 'Λ  b  raw'],
    ['继续点取并',!returns ? '未到达' : second && !mode.value ? 'Λ  a  raw' : 'Λ  a  b  raw']
  ]
})
</script>
<template>
  <StudyFigure label="A 和 B 怎样共用 relay 的出口关系">
    <div class="controls">
      <button v-for="(s,i) in ['返回 p 或递归','也可返回新来源','只有递归']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button>
    </div>
    <div class="controls">
      <button :aria-pressed="which===0" @click="which=0">A 传 raw</button>
      <button :aria-pressed="which===1" @click="which=1">B 传 clean</button>
    </div>
    <div class="sheet relation">
      <span>出口关系</span>
      <b class="mono">{{ ['Λ → Λ　p → ret','Λ → Λ,ret　p → ret','∅'][mode] }}</b>
    </div>
    <div class="sheet rows" aria-live="polite">
      <div v-for="([key,value],i) in rows" :key="key" :class="{value:i===5}">
        <span>{{key}}</span><b class="mono">{{value}}</b>
      </div>
    </div>
    <div class="hint">{{mode===2 ? 'A 进入了 relay，但没有继续点能收到返回。' :
      which===0 ? 'a 来自本次返回，旧 b 走旁路。' : mode===1 ? '旧 b 已经被覆盖。这次 b 的标记从零产生。' : '出口关系虽有 p → ret，B 没有传入 p 的标记。'}}</div>
  </StudyFigure>
</template>
<style scoped>
.relation,.rows>div {display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:4px}
.relation {margin-bottom:9px;color:var(--ink)}
.rows>div{padding:5px}
.rows>div:last-child{border-top:1px solid var(--line)}
.rows b{white-space:pre}
</style>
