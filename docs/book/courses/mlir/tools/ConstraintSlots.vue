<script setup>
import { ref, computed } from 'vue'
const share=ref(true),step=ref(4)
const valid=computed(()=>!share.value||step.value===2)
</script>

<template>
  <section class="bench device-plot" aria-label="两个整数属性需要相等吗">
    <strong>两个整数属性需要相等吗</strong>
    <div class="bar"><button :aria-pressed="share" @click="share=true">复用 %n</button><button :aria-pressed="!share" @click="share=false">独立的 %n 与 %s</button></div>
    <div class="bar">步幅<button v-for="n in [0,2,4]" :key="n" :aria-pressed="step===n" @click="step=n">{{n}}</button></div>
    <div class="stack mono">
      <div class="band on"><span>count = 2 : i32</span><span>→ %n</span></div>
      <div class="band" :class="valid?'on':'edge'"><span>step = {{step}} : i32</span><span>→ {{share?'%n':'%s'}}</span></div>
    </div>
    <div class="result" aria-live="polite">{{valid?(share?'两处都能取 2 : i32。':'两个属性各自满足整数约束。'):'冲突。一个变量不能同时取 2 和 '+step+'。'}}<small v-if="step===0">另由静态定义验证时，步幅为零本身便不合法。</small></div>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
