<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const n=ref(1)
const lanes=['每轮重算','先测试再递增','末尾直接递增']
const lines=computed(()=>{
  const success='返回 715827883'
  const last='加三溢出'
  const common=['输出 2147483647','i 更新为 715827883']
  const test=n.value===1?'退出循环':'还有下一轮'
  return [ [...common,test,n.value===1?success:'乘三溢出'],
           [...common,test,n.value===1?success:last], [...common,last] ]
})
</script>
<template>
<StudyFigure label="最后一次输出以后还要不要递增">
  <div class="controls">
    <button v-for="i in [1,2]" :key="i" :aria-pressed="n===i" @click="n=i">n = {{715827882+i}}</button>
  </div>
  <div class="lanes" aria-live="polite">
    <div class="sheet" v-for="(list,i) in lines" :key="i">
      <strong>{{lanes[i]}}</strong>
      <div class="steps"><span v-for="(s,k) in list" :key="s" :class="{value:k===list.length-1}">{{s}}</span></div>
    </div>
  </div>
  <div class="hint">{{n===1?'前两版都能正常返回。末尾多做一次加法，第三版就会溢出。':'这次确实需要下一项。三版都在记录一个数后失败，报告同一种溢出。'}}</div>
</StudyFigure>
</template>
<style scoped>
.pa-view{container-type:inline-size}
.lanes{display:grid;gap:10px}
.steps{display:flex;flex-wrap:wrap;column-gap:.5em}
.steps span:not(:last-of-type)::after{content:' →';color:var(--muted)}
@container (min-width:580px){.lanes{grid-template-columns:repeat(3,1fr)}.steps{flex-direction:column}.steps span:not(:last-of-type)::after{content:''}.steps span{padding-top:6px}}
</style>
