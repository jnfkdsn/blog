<script setup>
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const separate=ref(true), target=ref('a')
const answers=computed(()=>{
 if(!separate.value) return target.value==='a'
   ? ['M1 写 a','M2 可能改到 a','两路的首个候选不同，不能直接转发 7。']
   : ['M1 可能改到 b','M2 写 b','M1 也许改到 b，也可能完全未触及它。']
 return target.value==='a'
   ? ['M1 写 a','跳过 M2 → M1','两路均由 M1 提供完整的 7。']
   : ['排除 M1 → M0','M2 写 b','直达路径需要入口处的 b。']
})
</script>
<template>
<StudyFigure label="从合流处查找可能改写本次读取的节点">
  <div class="controls">读取
    <button v-for="v in ['a','b']" :key="v" :aria-pressed="target===v" @click="target=v">*{{v}}</button>
  </div>
  <div class="controls">
    <button :aria-pressed="separate" @click="separate=true">已证分离</button>
    <button :aria-pressed="!separate" @click="separate=false">可能重叠</button>
  </div>
  <div aria-live="polite">
    <div class="sheet top mono">Use(*{{target}}) → M3 = Phi(C:M1, W:M2)</div>
    <div class="paths">
      <div v-for="(edge,i) in ['C → J','W → J']" :key="edge">
        <b>↓　沿 {{edge}}</b>
        <div class="sheet" :class="{active:separate&&target==='a'}">{{ answers[i] }}</div>
      </div>
    </div>
    <div class="hint">M1 写入 7，M2 写入 9。倒查在每条路遇到第一个不能排除的写入时就停。</div>
    <strong>{{ answers[2] }}</strong>
  </div>
</StudyFigure>
</template>
<style scoped>
.paths{display:grid;grid-template-columns:1fr 1fr;gap:7px;text-align:center}
.top{text-align:center;overflow-wrap:anywhere}
.paths b{display:block;margin:8px 0}
.paths .sheet{height:calc(100% - 42px);display:grid;align-items:center}
</style>
