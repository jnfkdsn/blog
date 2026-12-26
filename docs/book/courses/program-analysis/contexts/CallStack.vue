<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const paired=ref(false)
const step=ref(3)
const stages=[
  ['A','—','—','准备调用 id(0)。'],
  ['in','A','0','形参接收 0。'],
  ['out','A','0','id 交出形参。出口本身没有写明是哪一次调用。'],
  ['afterA','—','0','返回 A，给 first 赋 0。'],
  ['B','—','—','准备调用 id(1)。'],
  ['in','B','1','形参接收 1。此刻在过程内部。'],
  ['out','B','1','第二次到达同一个出口。'],
  ['afterB','—','1','返回 B，给 second 赋 1。']
]
const rows=computed(()=>paired.value ? stages : [...stages.slice(0,3),['afterB','—','0','图上有这条边，但 B 还没调用过 id。']])
const frame=computed(()=>rows.value[step.value])
function change(mode:boolean) {
  if(mode!==paired.value) {
    step.value=Math.min(step.value,3)
    paired.value=mode
  }
}
</script>

<template>
  <StudyFigure label="同一出口的两条返回边">
    <div class="controls">
      <button :aria-pressed="!paired" @click="change(false)">错接返回</button>
      <button :aria-pressed="paired" @click="change(true)">按栈匹配</button>
    </div>
    <div class="trail">
      <template v-for="(r,j) in rows" :key="j">
        <span v-if="j">→</span>
        <button class="mono" :aria-pressed="step===j" :aria-label="'位置 '+j+' '+r[0]" @click="step=j">{{ r[0] }}</button>
      </template>
    </div>
    <div class="sheet" aria-live="polite">
      <div>栈顶　<b>{{ paired ? frame[1] : '未记录' }}</b>　传递的值　<b>{{ frame[2] }}</b></div>
      <div class="hint">{{ frame[3] }}</div>
      <div v-if="frame[0]==='out'" class="value">
        可返至 {{ paired ? 'after'+frame[1] : 'afterA 或 afterB' }}
      </div>
    </div>
    <div class="controls">
      <button :disabled="step===0" @click="step--">上一步</button>
      <button :disabled="step===rows.length-1" @click="step++">下一步</button>
    </div>
  </StudyFigure>
</template>

<style scoped>
.trail {display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin:12px 0}
.trail button {padding:5px 8px}
</style>
