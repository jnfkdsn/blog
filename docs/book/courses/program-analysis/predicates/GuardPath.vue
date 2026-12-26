<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'

const join = ref(false)
const x = ref(150)
const path = computed(() => x.value < 100 ? 'A → L → U' : join.value ? 'A → U' : 'A → R → 返回')
const reach = computed(() => x.value < 100 || join.value)
</script>

<template>
  <StudyFigure label="真边能否为 U 提供上界">
    <div class="controls">
      <button :aria-pressed="!join" @click="join=false">假边返回</button>
      <button :aria-pressed="join" @click="join=true">假边也到 U</button>
    </div>
    <div class="fork mono">
      <div class="start">A<br>x &lt; 100</div>
      <div class="leg" :class="{taken:x<100}">真 → L → U</div>
      <div class="leg" :class="{taken:x>=100}">假 → {{join?'U':'R → 返回'}}</div>
    </div>
    <div class="controls">
      <button v-for="k in [99,110,150]" :key="k" :aria-pressed="x===k" @click="x=k">x = {{ k }}</button>
    </div>
    <div class="sheet" aria-live="polite">
      <div class="value">{{path}}</div>
      <div>{{reach ? '这次 U 的比较结果为'+(x<128?'真。':'假。') : '这个输入到不了 U。'}}</div>
    </div>
    <div class="hint">{{join?'两条路都可到 U。即使这次比较为真，也不能断言所有输入都小于 128。':'凡是能到 U 的输入都小于 100，U 的比较恒真。'}}</div>
  </StudyFigure>
</template>

<style scoped>
.fork {display:grid; grid-template-columns:1fr 1.7fr;gap:6px;align-items:stretch}
.start,.leg {border:1px solid var(--line);border-radius:8px;padding:8px;text-align:center}
.start {grid-row:span 2;align-content:center}
.taken {background:var(--wash);color:var(--ink);border-color:var(--ink);font-weight:600}
</style>
