<script setup>
import { ref, computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const step=ref(3), replay=ref(false)
const rows=computed(()=>{
  const x=replay.value&&step.value>=3
  return [
    ['a','b',step.value>=3?'x':'—'],
    ['s','a','q'],['q',step.value>=2?'a':'','—'],['x',x?'b':'','—']
  ]
})
const queue=computed(()=>[['a ↦ &b','s ↦ &a'],['s ↦ &a'],['q ↦ &a'],replay.value?['x ↦ &b']:[],[]][step.value])
const label=computed(()=>['登记复制边和两项取址事实。','a 暂时没有出边。','经 s → q 得知 q 指向 a。',
  replay.value?'建立 a → x，同时传送旧目标 b。':'建立 a → x，只等以后新增的目标。',
  'x 的事实也已处理。'][step.value])
</script>
<template>
<StudyFigure label="间接读 x = *q 的传播次序">
  <div class="controls">
    <button v-for="v in [false,true]" :key="String(v)" :aria-pressed="v===replay" @click="replay=v;step=Math.min(step,3)">{{v?'建边时补传':'只传新事实'}}</button>
  </div>
  <div class="sheet mono">
    <div class="row"><span>行</span><span>目标集合</span><span>复制到</span></div>
    <div v-for="r in rows" :key="r[0]" class="row" :class="{active:step>=3&&'ax'.includes(r[0])}">
      <b>{{r[0]}}</b><span>{{ r[1]?'{'+r[1]+'}':'∅' }}</span><span>{{r[2]}}</span>
    </div>
  </div>
  <div class="controls">
    <button :disabled="step===0" @click="step=0">回到取址</button>
    <button :disabled="!queue.length" @click="step++">处理队首</button>
    <span>已出队 {{step}} 项</span>
  </div>
  <div aria-live="polite">
    队列　<b class="mono">{{queue.join('，')||'空'}}</b><br>{{label}}
    <div v-if="step>=3" class="value">{{replay?'P(x) 已含 b，满足读约束。':'队列已空，P(x) 却漏掉了 b。'}}</div>
  </div>
</StudyFigure>
</template>
<style scoped>
.row{display:grid;grid-template-columns:1fr 2fr 1.4fr;text-align:center;line-height:2.1;border-radius:4px}
</style>
