<script setup>
import { computed,ref } from 'vue'
const tiles=[[0,0],[0,3],[2,0],[2,3]]
const sel=ref(3)
const block=computed(()=>{
  const [r,c]=tiles[sel.value], h=Math.min(2,3-r), w=Math.min(3,5-c)
  const b=Array.from({length:3},(_,j)=>j<w?100+c+j:0)
  const mask=Array.from({length:6},(_,p)=>Math.floor(p/3)<h && p%3<w)
  const a=mask.map((on,p)=>on?10*(r+Math.floor(p/3))+c+p%3:0)
  const sum=a.map((v,p)=>v+b[p%3])
  return {a,b,sum,mask,h,w}
})

</script>

<template>
  <section class="bench" aria-label="偏置的广播与尾块写掩码">
    <strong>选择块的起点</strong>
    <div class="bar"><button v-for="(pair,k) in tiles" :key="k" @click="sel=k" :aria-pressed="k===sel">({{pair.join(',')}})</button></div>
    偏置 · 先按列读，再重复两行
    <div class="matrix" style="--n:3"><span v-for="(b,j) in block.b" :key="j" :class="j<block.w?'hit':'off'">{{b}}</span></div>
    <div class="arrays">
      <div>C 的六个位置<div class="matrix" style="--n:3"><span v-for="(a,t) in block.a" :key="t" :class="block.mask[t]?'hit':'off'">{{a}}</span></div></div>
      <div>相加后的六项<div class="matrix" style="--n:3"><span v-for="(v,t) in block.sum" :key="t" :class="block.mask[t]?'hit':'alt'">{{v}}</span></div></div>
    </div>
    <small>实框表示有效位置。相加后的虚框不写回。</small>
    <div class="result" aria-live="polite">交付 {{block.h*block.w}} 项，依次为 {{block.sum.filter((_,i)=>block.mask[i]).join('、')}}。</div>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
