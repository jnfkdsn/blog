<script setup>
import { ref,computed } from 'vue'
import Diagram from '../planning/Diagram.vue'
const n=ref(3)
const rows=[
 ['M0 · 检查循环','', '创建 step，留下返回位置 M1。'],
 ['M1 · 等待','S0 · i=3，s=9','计算奇数 k。'],
 ['M1 · 等待','S1 · i=3，s=9，k=7','现在才轮到写出 3。'],
 ['M1 · 等待','S2 · i=3，s=9，k=7','调用 B(7)，将 30 交给返回槽。'],
 ['M1 · r=30','','取出 r，推进 i。'],
 ['M0 · 检查循环','','下一轮的目标是 A。']
]
const row=computed(()=>rows[n.value])
</script>
<template>
  <Diagram title="逐条执行第 4 轮，观察哪一帧能向前走">
    <div class="switches">
      <button @click="n--" :disabled="!n">上一步</button>
      <button @click="n++" :disabled="n===5">下一步</button>
      <button @click="n=0">回到轮首</button>
    </div>
    <div aria-live="polite">
      <div class="sub">调用栈 · 高亮为栈顶</div>
      <div class="boxes" style="--cols:1">
        <div :class="row[1]?'mark':'faint'">{{row[1]?'step　'+row[1]:'没有 step 帧'}}</div>
        <div :class="!row[1]?'mark':''">main　{{row[0]}}　{{n===5?'i=4，s=30':'i=3，s=9'}}</div>
      </div>
      <div class="row"><strong>已发事件</strong><span class="mono">{{n<3?'0　1　2':'0　1　2　3'}}</span></div>
      <div class="note">接下来{{row[2]}}</div>
    </div>
  </Diagram>
</template>
