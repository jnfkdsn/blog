<script setup>
import { ref,computed } from 'vue'
import '../recovery/trace.css'
const ix=ref(1)
const size=[14,11,50,77]
const groups=[[0,1,2,3],[0,0,0,0],[0,0,1,1]]
const width=computed(()=>groups[ix.value].map(g=>Math.max(...size.filter((v,i)=>groups[ix.value][i]===g))))
const sum=power=>width.value.reduce((s,n)=>s+n**power,0)
</script>
<template>
  <figure class="restore-fig">
    <strong>四份文档，三种矩形批次</strong>
    <div class="opts">
      <button v-for="(s,i) in ['逐段','同批','分两桶']" :key="i" :aria-pressed="ix===i" @click="ix=i">{{ s }}</button>
    </div>
    <div class="row" v-for="(s,i) in size" :key="i">
      <small>组 {{ groups[ix][i]+1 }}</small>
      <div><i :style="{width:s/77*100+'%'}"></i><i :style="{width:(width[i]-s)/77*100+'%'}"></i></div>
      <span>{{ s }} + {{ width[i]-s }}</span>
    </div>
    <div class="note" aria-live="polite">{{ sum(1) }} 行，其中 {{ sum(1)-152 }} 行填充。每层每个头计算 {{ sum(2) }} 个位置对，有效占比 {{ (874600/sum(2)).toFixed(1) }}%。</div>
    <figcaption>按文档 1–4 排列。绿色为有效位置，橙色为补齐的行数。完整计算矩形时，分数矩阵的两个维度都会受到填充影响。</figcaption>
  </figure>
</template>
<style scoped>
.row {display:grid;grid-template-columns:2em 1fr 4.2em;gap:.5rem;align-items:center;margin:.5em 0}
.row span {text-align:right}
.row div {display:flex}
.row i {height:.95rem;background:var(--sea)}
.row i+i {background:var(--sand)}
</style>
