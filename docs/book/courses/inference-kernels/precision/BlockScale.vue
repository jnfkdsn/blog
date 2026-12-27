<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const a=ref(7),mode=ref(1),grid=[0,.5,1,1.5,2,3,4,6]
const s=computed(()=>mode.value?2**Math.ceil(Math.log2(a.value/6)):a.value/6)
function round(v){
 const d=grid.map(z=>Math.abs(z*s.value-v)),m=Math.min(...d)
 return grid[grid.findIndex((_,i)=>Math.abs(d[i]-m)<1e-10&&i%2===0)]??grid[d.indexOf(m)]
}
const show=v=>Number(v.toFixed(4))
</script>
<template>
<figure class="ker pr-blockscale">
 <div class="panel">
  <div class="top">同一组里的峰值与小数<span class="label">E2M1 数据码</span></div>
  <label class="line">峰值 {{a}}<input type="range" min="3" max="14" step="0.25" v-model.number="a"></label>
  <div class="options"><button v-for="(n,i) in ['理想乘数','二次幂乘数']" :key="i" @click="mode=i" :aria-pressed="mode===i">{{n}}</button></div>
  <div class="metrics"><span v-for="x in [0.4,1.25,a]" :key="x">原值 {{x}}<b>{{show(round(x)*s)}}</b>码值 {{round(x)}}</span></div>
  <div class="answer" aria-live="polite">乘数 {{show(s)}}，可表示的最大值为 {{show(6*s)}}。绝对值不超过 {{show(s/4)}} 的数会舍入为零。</div>
 </div>
 <figcaption>每格粗体为还原值。保持二次幂乘数，把峰值从 6 移到 6.25，观察整组的刻度跳变。</figcaption>
</figure>
</template>
