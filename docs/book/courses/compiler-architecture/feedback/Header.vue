<script setup>
import { computed,ref } from 'vue'
import Diagram from '../planning/Diagram.vue'
const prefix=ref('AA'),start=ref('osr')
const sum=computed(()=>prefix.value==='AA'?4:10)
const i=computed(()=>start.value==='osr'?2:0)
const s=computed(()=>start.value==='osr'?sum.value:0)
</script>
<template>
  <Diagram title="同一个循环头，两条初次进入的边">
    <div class="sub">先解释两轮，余下的目标固定为 A、B、A。改变前两项，或改用普通入口。</div>
    <div class="switches">
      <button v-for="t in ['AA','AB']" :key="t" :aria-pressed="prefix===t" @click="prefix=t">已执行 {{t}}</button>
    </div>
    <div class="boxes">
      <button :aria-pressed="start==='entry'" @click="start='entry'">普通入口<br>0，0</button>
      <button :aria-pressed="start==='osr'" @click="start='osr'">OSR 入口<br>2，{{sum}}</button>
    </div>
    <div class="center">↘　　　↙</div>
    <div aria-live="polite">
      <div class="boxes" style="--cols:1"><div class="mark">header(i={{i}}, s={{s}})　⟲ 回边</div></div>
      <div class="row"><strong>已有日志</strong><span>0　1</span></div>
      <div class="row"><strong>下一轮</strong><span>写出 {{i}}，将 {{s}} 加上 {{2*i+1}}</span></div>
      <div class="note" :class="{alert:!i}">{{i?'正确接续，两轮的贡献已包含在 '+s+' 中。':'重新执行会从 0 开始重复写入，已有前缀还在。'}}</div>
    </div>
  </Diagram>
</template>
