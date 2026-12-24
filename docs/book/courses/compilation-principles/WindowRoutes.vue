<script setup>
import {computed,ref} from 'vue'
import Panel from './StorageFigure.vue'
const k=ref(4),start=ref(1),step=ref(1)
const cells=computed(()=>Array.from({length:6},(_,j)=>{
  const left=j<k.value
  const local=left?j:j-k.value
  return {j,src:left?'L':'R',offset:1+local*(left?step.value:1),
    value:(left?10:20)+local,selected:j>=start.value&&j<start.value+3}
}))
const block=computed(()=>cells.value.filter(c=>c.selected))
const route=computed(()=>{
  if(start.value>=k.value) return '右表连续段'
  if(start.value+3>k.value) return '通用路径，窗口跨界'
  return step.value===1?'左表连续段':'通用路径，左表隔列取数'
})
</script>
<template>
  <Panel>
    <label>左表宽度 k = {{k}}<input v-model.number="k" type="range" min="0" max="6"></label>
    <label>窗口起点 a = {{start}}<input v-model.number="start" type="range" min="0" max="3"></label>
    <div class="controls">左表步长
      <button v-for="s in [1,2]" :key="s" type="button" :aria-pressed="step===s" @click="step=s">{{s}}</button>
    </div>
    <div class="grid windows">
      <div v-for="c in cells" :key="c.j" :class="{selected:c.selected}">
        <small>列 {{c.j}}</small><b>{{c.value}}</b>{{c.src}}+{{c.offset}}
      </div>
    </div>
    <div class="note" aria-live="polite">
      <b>{{route}}</b>
      <div>读 {{block.map(c=>c.src+'+'+c.offset).join('、')}}，得到 [{{block.map(c=>c.value).join(', ')}}]</div>
    </div>
    <figcaption>每份分配的首个有效元素都在位置 1。L+3 指左表底层存储的第 3 号位置。改变步长时保持逻辑数值不变。</figcaption>
  </Panel>
</template>
<style scoped>
.windows{grid-template-columns:repeat(6,minmax(0,1fr))}
.windows small,.windows b{display:block}
.windows small{font-size:11px}
.windows b{font-size:16px;line-height:2}
</style>
