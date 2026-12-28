<script setup>
import { ref } from 'vue'
const stage = ref(2)
const steps = ['复制初值', '乘加完成', '加偏置', '交给宿主']
const notes = [
  '两份函数都先复制只读的 D。图中只跟踪行 1、列 0，复制操作覆盖整张表。',
  '两次乘加都更新第一块缓冲。两份函数此时保留的值相同。',
  '只交付 Z 时可以改写原格。还要交付 C 时，第二块先复制 18，再在副本上加 10。',
  '外层调用者将返回值复制到宿主提供的输出空间。两次调用中的 D 都仍是 8。'
]
</script>

<template>
  <section class="bench" aria-label="同一格的三个值怎样保存在缓冲区里">
    <strong>同一格的三个值怎样保存在缓冲区里</strong>
    <div class="bar">
      <button v-for="(step,k) in steps" :key="step" :aria-pressed="stage===k" @click="stage=k">{{ step }}</button>
    </div>
    <div class="tracks">
      <div v-for="both in [false,true]" :key="String(both)">
        <b>{{ both ? '@both' : '@last' }}</b>
        <small>{{ both ? '交付 C 和 Z' : '只交付 Z' }}</small>
        <div class="cell">只读 D　8</div>
        <small>↓ 复制</small>
        <div class="cell active">缓冲 1<br>{{ stage === 0 ? '8' : (!both && stage >= 2 ? 'Z = 28' : 'C = 18') }}</div>
        <template v-if="stage>=2">
          <small>{{ both ? '↓ 复制后加 10' : '在缓冲 1 加 10' }}</small>
          <div class="cell" :class="{active:both, spare:!both}">{{ both ? '缓冲 2' : '无需' }}<br>{{ both ? 'Z = 28' : '第二块' }}</div>
        </template>
        <template v-if="stage===3">
          <small class="host">{{ both ? '@read_both' : '@read_last' }}<br>↓ 复制到宿主</small>
          <div class="cell">{{ both ? 'C = 18' : 'Z = 28' }}<div v-if="both">Z = 28</div></div>
        </template>
      </div>
    </div>
    <div class="result" aria-live="polite">{{ notes[stage] }}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.tracks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.55rem;text-align:center}
.cell{background:var(--vp-c-bg);padding:.45rem .1rem;border-radius:8px;font-variant-numeric:tabular-nums}
.cell.active{background:var(--vp-c-brand-soft);color:var(--tone);font-weight:600}
.tracks small{padding:.32rem 0}
.tracks .host{margin-top:.5rem;border-top:1px dashed var(--vp-c-divider)}
.cell.spare{background:transparent;color:var(--vp-c-text-2);outline:1px dashed var(--vp-c-divider);outline-offset:-1px}
@media(max-width:480px){
  .bench .bar{display:grid;grid-template-columns:1fr 1fr}
  .bar button{justify-content:center}
}
</style>
