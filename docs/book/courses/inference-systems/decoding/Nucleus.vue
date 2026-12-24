<script setup>
import {ref, computed} from 'vue'
import '../recovery/trace.css'
const t=ref(1), p=ref(.65), k=ref(3)
const curve=computed(()=>{
  const w=[6,3,1].map((v,i)=>i<k.value ? v**(1/t.value) : 0)
  const total=w.reduce((a,b)=>a+b,0)
  let cum=0, mass=0
  const bars=w.map(v=>{
    const on=cum < p.value*total && v>0
    cum+=v
    if(on)mass+=v
    return {v,on}
  })
  return bars.map(b=>({...b,share:b.v/total,out:b.on?b.v/mass:0}))
})
const pct=x=>(100*x).toFixed(1)+'%'
</script>
<template>
<figure class="restore-fig">
  <strong>保留候选后重新计算累计概率</strong>
  <div class="opts">温度<button v-for="x in [.5,1,2]" :key="x" :aria-pressed="t===x" @click="t=x">{{x}}</button></div>
  <div class="opts">Top-k<button v-for="x in [3,2]" :key="x" :aria-pressed="k===x" @click="k=x">前 {{x}} 名</button></div>
  <div class="opts">Top-p<button v-for="x in [.65,.75,.9]" :key="x" :aria-pressed="p===x" @click="p=x">{{x}}</button></div>
  <div aria-live="polite">
    <div class="bar">
      <span v-for="(b,i) in curve" :key="i" :style="{width:pct(b.share)}" :class="['teal','blue','gold'][i]">{{b.share?i+1:''}}</span>
      <i :style="{left:pct(p)}"></i>
    </div>
    <div class="cells"><span v-for="(b,i) in curve" :key="i" :class="['teal','blue','gold'][i]">{{i+1}} 名<br>{{pct(b.share)}}</span></div>
    <div class="note">最终抽样概率<div class="cells"><span v-for="(b,i) in curve" :key="i" :class="b.on?['teal','blue','gold'][i]:''">{{pct(b.out)}}</span></div></div>
  </div>
  <figcaption>竖线表示累计阈值。保留到竖线为止，跨线的整段都计入。数字四舍五入到 0.1%。</figcaption>
</figure>
</template>
<style scoped>
.bar {display:flex;margin:1.3rem 0 .7rem;position:relative}
.bar span {text-align:center;line-height:2.5;overflow:hidden}
.bar i {position:absolute;top:-6px;bottom:-6px;border-left:2px dashed var(--vp-c-text-1)}
</style>
