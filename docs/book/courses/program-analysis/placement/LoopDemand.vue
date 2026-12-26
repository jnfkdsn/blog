<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const use=ref(true), n=ref(2)
const round=ref(0)
const names=['A','AH','H','B','N','NH','W','Z']
const losses=computed(()=>use.value?[['N','Z'],['NH'],['H'],['B','W']]:[['A','N'],['AH','NH'],['H'],['W'],['Z']])
const off=computed(()=>losses.value.slice(0,round.value).flat())
function toggle(){use.value=!use.value;round.value=0}
</script>
<template>
<StudyFigure label="一次同步迭代消去哪些 Delay 候选">
  <div class="controls">
    <button @click="toggle">{{use?'去掉 W 的使用':'恢复 W 的使用'}}</button>
    <span>最早点 {{use?'A':'B'}}</span>
  </div>
  <div class="cells">
    <div v-for="b in names" :key="b" class="sheet mono" :class="{active:!off.includes(b)}">{{b}} {{off.includes(b)?'0':'1'}}</div>
  </div>
  <div class="controls">
   <button @click="round=0">重置</button>
   <button :disabled="round===losses.length" @click="round++">下一轮</button>
   <button @click="round=losses.length">到稳定</button>
  </div>
  <div aria-live="polite">
    第 {{round}} 轮　{{round?'本轮变假 '+losses[round-1].join('、'):'初值设为全 1，每个点都暂时保留。'}}
    <div class="value" v-if="round===losses.length">最晚点 {{use?'AH，只在首次进入时经过':'B，每轮经过一次'}}</div>
  </div>
  <div class="controls">
    <label>执行 {{n}} 轮　<input type="range" min="0" max="6" v-model.number="n"></label>
  </div>
  <div class="sheet">原图求值 {{n+Number(use)}} 次　最晚方案 {{use?1:n}} 次</div>
</StudyFigure>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;text-align:center}
.cells .sheet{padding:6px 0}input{vertical-align:middle;max-width:125px;accent-color:var(--ink)}
</style>
