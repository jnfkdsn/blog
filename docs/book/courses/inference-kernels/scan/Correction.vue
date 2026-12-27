<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const choice=ref(0), step=ref(0.5)
const axes=[[1,0],[0.6,0.8],[0,1],[-1,0]]
const ex=computed(()=>{
 const [x,y]=axes[choice.value], d=4*step.value
 const old=x+y/2, effect=x*d/2, pred=old+effect
 return {d,old,effect,pred,actual:3-pred,naive:3-old}
})
const n=x=>Number(x.toFixed(2))
</script>
<template>
<figure class="ker corr">
 <div class="panel">
  <div class="top">第二把键与第一把键的夹角<span class="label">每步衰减一半</span></div>
  <div class="options"><button v-for="(s,i) in ['同向','(0.6, 0.8)','正交','反向']" :key="i" :aria-pressed="choice===i" @click="choice=i">{{s}}</button></div>
  <label class="line">第一步 β = {{step}}<input type="range" min="0" max="1" step="0.25" v-model.number="step"></label>
  <div class="metrics"><span>只看入口的预测<b>{{n(ex.old)}}</b></span><span>第一步的贡献<b>{{n(ex.effect)}}</b></span><span>实际预测<b>{{n(ex.pred)}}</b></span></div>
  <div class="answer" aria-live="polite">第一行写入 {{ex.d}}。第二行要写 {{n(ex.actual)}}，忽略第一行则写 {{n(ex.naive)}}。{{ex.effect===0?'两次写入在这一列可以独立计算。':'差额取决于第一把键投到第二把键上的分量。'}}</div>
 </div>
 <figcaption>第二步目标为 3、步长为 1。保持第一步输入不变，旋转第二把单位键，观察第一步写入对下一次预测的贡献何时改变符号。</figcaption>
</figure>
</template>
