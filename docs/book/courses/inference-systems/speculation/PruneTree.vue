<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const budget=ref(3)
const off=ref(false)
const nodes=['A','B','A0','A1','B0','B1'], weights=[4,4,1,3,3,1]
const selected=computed(()=>(off.value?[0,1,2,5,3,4]:[0,1,3,4,2,5]).slice(0,budget.value))
const score=computed(()=>selected.value.reduce((s,i)=>s+weights[i],0))
</script>

<template>
  <figure class="restore-fig">
    <label>可用候选行数　{{budget}}<input type="range" min="0" max="6" v-model.number="budget"></label>
    <div class="opts"><button :aria-pressed="!off" @click="off=false">按目标排序</button><button :aria-pressed="off" @click="off=true">高估 A0、B1</button></div>
    <div class="root">已知前缀</div>
    <div class="cells">
      <span v-for="i in [0,1]" :key="i" :class="selected.includes(i)?'teal':'blue'">{{nodes[i]}} · 1/2</span>
    </div>
    <div class="cells">
      <span v-for="i in [2,3,4,5]" :key="i" :class="selected.includes(i)?'teal':'blue'">{{nodes[i]}}<br>{{weights[i]}}/8</span>
    </div>
    <div class="note" aria-live="polite">实际期望覆盖 {{score}}/8 步。{{selected.length?'选中 '+selected.map(i=>nodes[i]).join('、')+'。':'未验证额外位置。'}}</div>
    <figcaption>青色为入选节点。始终显示真实路径质量，错误估计只影响选谁。将预算从 3 改成 2 或 6，观察误排何时会造成损失。</figcaption>
  </figure>
</template>

<style scoped>
.root{text-align:center}.cells span{border-top:3px solid currentColor}
</style>
