<script setup>
import {computed,ref} from 'vue'
import '../recovery/trace.css'
const a=ref(1), b=ref(3)
const share=computed(()=>a.value/(a.value+b.value))
const pct=x=>(100*x).toFixed(1)+'%'
</script>
<template>
<figure class="restore-fig">
  <strong>A、B 各占一半，改变接到 0 的机会</strong>
  <div class="opts">A 后接 0<button v-for="i in 4" :key="i" :aria-pressed="a===i" @click="a=i">{{i}}/4</button></div>
  <div class="opts">B 后接 0<button v-for="i in 4" :key="i" :aria-pressed="b===i" @click="b=i">{{i}}/4</button></div>
  <div aria-live="polite">
    原模型的八份概率
    <div class="cells"><span v-for="i in 8" :key="i" :class="i<=4?(i<=a?'teal':'lost'):(i<=4+b?'blue':'lost')">{{i<=4?(i<=a?'A0':'A1'):(i<=4+b?'B0':'B1')}}</span></div>
    <div v-for="(fraction,i) in [0.5,share]" :key="i">
      {{i?'整句条件化':'局部掩码'}}
      <div class="bar"><span class="teal" :style="{width:100*fraction+'%'}"></span><span class="blue" :style="{width:100*(1-fraction)+'%'}"></span></div>
      <div class="labels"><span>A0　{{pct(fraction)}}</span><span>B0　{{pct(1-fraction)}}</span></div>
    </div>
    <div class="note">共 {{a+b}} 份成功，A0 占其中的 {{a}} 份。{{a===b?'两种转移相同。':'逐步过滤仍然给 A 一半的概率。'}}</div>
  </div>
  <figcaption>灰色部分是被整句筛选丢弃的概率。两边都至少保留一份，因而第一步不会被局部掩码改变。</figcaption>
</figure>
</template>
<style scoped>
.opts button {padding-inline:.44rem}
@media (max-width:360px){.opts{gap:.23rem}.opts button {padding-inline:.35rem}}
.bar,.labels {display:flex;justify-content:space-between}
.bar {height:1.35em;border-radius:.3em;overflow:hidden;margin:.35rem 0 .1rem}
.labels {margin-bottom:.7rem}
.lost {color:var(--vp-c-text-2);background:var(--vp-c-default-soft);text-decoration:line-through}
</style>
