<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const at=ref(0)
const plans=[
  ['第二项拒绝',[7,29,13,2],1,2,'替代词 17 还要作为输入。'],
  ['全部接受',[7,29,17,2],3,4,'末行直接给出额外词 13。'],
  ['首项为 EOS',[7,29,17,2],1,1,'29 结束生成，不再取下一行。'],
  ['只剩两项',[7,29,17,2],2,2,'长度预算用尽，2 不会被交付。'],
]
const scores=[29,17,2,13]
const plan=computed(()=>plans[at.value])
</script>

<template>
  <figure class="restore-fig">
    <div class="opts"><button v-for="(p,i) in plans" :key="i" :aria-pressed="at===i" @click="at=i">{{p[0]}}</button></div>
    <div class="cells"><b v-for="x in ['行','输入','首选','提议','决定']" :key="x">{{x}}</b></div>
    <div v-for="(y,i) in scores" :key="i" class="cells">
      <b>{{i}}</b><span :class="i<=plan[2]?'blue':''">{{plan[1][i]}}</span><span>{{y}}</span><span>{{plan[1][i+1]??'—'}}</span>
      <span :class="i<plan[2]?'teal':i<plan[3]?'gold':''">{{i>=plan[3]?'停用':i<plan[2]?'接受':i===3?'额外':'替换'}}</span>
    </div>
    <div class="note" aria-live="polite">输出 {{ scores.slice(0,plan[3]).join('、') }}。{{plan[4]}}</div>
    <figcaption>蓝色输入的 KV 可以保留。独立看每一行，保留输入和采用该行预测是两件事。</figcaption>
  </figure>
</template>
