<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const n=ref(6),cap=ref(4)
</script>
<template>
 <Diagram title="切换现场容量，观察哪些工作要重新做">
  <div class="switches">构建行宽<button v-for="x in [4,6]" :key="x" :aria-pressed="n===x" @click="n=x">{{x}}</button></div>
  <div class="switches">现场暂存<button v-for="x in [0,4]" :key="x" :aria-pressed="cap===x" @click="cap=x">{{x}} 格</button></div>
  <div class="boxes"><strong>专用入口</strong><strong>固定解释循环</strong>
    <div class="node mono">compiled_{{n}}</div><div class="node mono">({{n}}, 0)　({{n}}, 15)</div>
    <div class="node">重算 {{n}} 项</div><div class="node now">掩码 {{cap?15:0}}<span class="sub">重算 {{n-cap}} 项</span></div>
  </div>
  <div class="sub">第二遍从哪里读，列号从零开始</div>
  <div class="boxes" :style="{'--cols':n}">
   <div v-for="j in n" :key="j" class="node" :class="{now:j<=cap}">{{j-1}}<span class="sub">{{j<=cap?'槽':'源'}}</span></div>
  </div>
  <div class="note" aria-live="polite">含第一遍，A 调用分数源 {{2*n}} 次，B 调用 {{2*n-cap}} 次。</div>
 </Diagram>
</template>
