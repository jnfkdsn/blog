<script setup>
import {ref, computed} from 'vue'
import '../recovery/trace.css'
const plan = ref(3), grammar = ref(4), forward = ref(5)
const early = ref(true)
const start = computed(()=>Math.max(7,plan.value))
const gpu = computed(()=>start.value+(early.value?0:grammar.value))
const end = computed(()=>Math.max(gpu.value+forward.value,start.value+grammar.value))
</script>
<template>
<figure class="restore-fig">
  <strong>前向何时要用文法掩码</strong>
  <div class="opts">
    <button :aria-pressed="early" @click="early=true">只在采样时用</button>
    <button :aria-pressed="!early" @click="early=false">前向启动前就要用</button>
  </div>
  <label>主机准备 H = {{ plan }}<input v-model.number="plan" type="range" min="1" max="10"></label>
  <label>更新掩码 G = {{grammar}}<input v-model.number="grammar" type="range" min="0" max="8"></label>
  <label>下次前向 F = {{forward}}<input v-model.number="forward" type="range" min="2" max="7"></label>
  <div class="axis">0<span>采样 {{end}}</span></div>
  <div class="lane"><div class="blue" :style="{width:100*plan/end+'%'}">H</div><div v-if="grammar" class="teal" :style="{left:100*start/end+'%',width:100*grammar/end+'%'}">G</div></div>
  <div class="lane"><div class="gold" :style="{width:700/end+'%'}">D</div><div class="teal" :style="{left:100*gpu/end+'%',width:100*forward/end+'%'}">F</div></div>
  <div class="note" aria-live="polite">编号在 7 就绪，掩码在 {{start+grammar}} 就绪。下次前向从 {{gpu}} 到 {{gpu+forward}}，最早在 {{end}} 开始采样。</div>
  <figcaption>上排主机，下排设备。横轴从本轮启动到下次可采样，随选择缩放。白色或深色空隙表示本条时间线在等待。</figcaption>
</figure>
</template>
<style scoped>
.lane {position:relative;height:2rem;background:var(--vp-c-bg);margin:.3rem 0}
.lane div {position:absolute;line-height:2rem;text-align:center;border-radius:4px;font-size:.78rem;font-weight:bold}
.axis{display:flex;justify-content:space-between}
</style>
