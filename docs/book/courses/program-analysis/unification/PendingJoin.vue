<script setup>
import { ref, computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const eager=ref(false), k=ref(2)
const joined=computed(()=>eager.value||k.value===3)
</script>
<template>
<StudyFigure label="r = p 的条件由哪一端触发">
  <div class="controls">
    <button :aria-pressed="!eager" @click="eager=false">条件合一</button>
    <button :aria-pressed="eager" @click="eager=true">立即合并</button>
  </div>
  <div class="controls">已处理至
    <button v-for="(op,i) in ['r = p','r = &a','p = &b']" :key="op" :aria-pressed="k===i+1" @click="k=i+1">{{i+1}}. {{op}}</button>
  </div>
  <div class="sheet" aria-live="polite">
    <div class="pair">
      <div :class="{active:joined}">来源 p<br><b>{{ k===3?'{a, b}':joined&&k===2?'{a}':'∅' }}</b></div>
      <div>{{ joined?'目标同类':'等待' }}</div>
      <div :class="{active:joined}">目的 r<br><b>{{ k===3?'{a, b}':k===2?'{a}':'∅' }}</b></div>
    </div>
    <div class="hint">{{joined?'待处理列表为空':'T(p) 上等待合并的节点为 T(r)'}}</div>
    {{ k===1?'两边都没有具名目标。':k===3?'p 得到了地址，两个目标类必须合并。':eager?'a 已反向进入 p，尽管没有来自 p 的目标。':'只有 r 得到地址，来源仍未触发合并。' }}
  </div>
</StudyFigure>
</template>
<style scoped>
.pair{display:grid;grid-template-columns:1fr auto 1fr;gap:8px;align-items:center;text-align:center}
.pair>div:not(:nth-child(2)){border:1px solid var(--line);border-radius:7px;padding:7px}
</style>
