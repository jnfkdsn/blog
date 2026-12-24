<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const options=[[10,100,5,50],[100,10,50,5],[1,10,9,100],[100,10,9,1]]
const n=ref(0), dims=computed(()=>options[n.value])
const data=computed(()=>{
 const [m,s,p,q]=dims.value
 return [['(AB)C',m*s*p,m*p*q,m*p],['A(BC)',s*p*q,m*s*q,s*q]]
})
const largest=computed(()=>Math.max(...data.value.map(t=>t[1]+t[2])))
</script>
<template>
 <figure class="ta-figure">
  <figcaption>按顺序选择四个尺寸</figcaption>
  <div class="ta-bar">
   <button v-for="(opt,r) in options" :key="r" @click="n=r" :aria-pressed="n===r">{{opt.join(' · ')}}</button>
  </div>
  <div aria-live="polite">
   <div class="ta-row"><b v-for="i in [0,1,2]" :key="i" class="ta-cell">{{'ABC'[i]}} {{dims[i]}}×{{dims[i+1]}}</b></div>
   <div class="plan" v-for="[label,a,b,size] in data" :key="label">
    <b>{{label}}</b>　首张中间表 {{size}} 格
    <div class="meter"><span :style="{width:a/largest*100+'%'}"></span><span :style="{width:b/largest*100+'%'}"></span></div>
    {{a}} + {{b}} = {{a+b}} 次乘法
   </div>
  </div>
  <div class="ta-note">同一组尺寸内，条长按乘法次数比较。前段为第一次矩阵乘法，后段为第二次。</div>
 </figure>
</template>
<style scoped>
.meter{display:flex;height:12px;border-radius:4px;overflow:hidden;background:var(--ta-stroke);margin:5px 0}
.meter span:first-child{background:var(--ta-accent)}
.meter span+span{background:var(--ta-warm)}
.plan{margin-top:14px}
</style>
