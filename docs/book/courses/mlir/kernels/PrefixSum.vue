<script setup>
import {computed,ref} from 'vue'
const n=ref(5), seed=ref(7), mode=ref(0)
const prod=[2,-3,6,-1,20]
const rows=computed(()=>{
 let good=seed.value, bad=seed.value
 const out=[]
 for(let k=0;k<n.value;k+=2){
   const a=prod.slice(k,Math.min(n.value,k+2))
   const s=a.reduce((u,x)=>u+x,0)
   const entry=good
   good+=s
   bad=mode.value===0?seed.value+s:mode.value===1&&a.length===1?bad:bad+s+(mode.value===2&&k>0?seed.value:0)
   out.push({k,entry,good,bad,a})
 }
 return out
})
</script>

<template>
  <section class="bench device-plot domain study" aria-label="从不同初值和块边界恢复左上角的部分和">
    <div class="cap"><b>C[0,0] 的两种更新</b><small>每块最多两项</small></div>
    <div class="line"><label>K = {{n}}<input v-model.number="n" type="range" min="0" max="5"></label></div>
    <div class="bar">初值<button v-for="s in [7,0]" :key="s" :aria-pressed="seed===s" @click="seed=s">{{s}}</button></div>
    <div class="bar"><button v-for="(s,i) in ['每块重启','跳过余块','每块都加初值']" :key="i" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
    <div class="stack"><div v-for="r in rows" :key="r.k" class="band" :class="r.bad!==r.good?'edge':''"><small>从 k={{r.k}} 起　乘积 {{r.a.join('，')}}</small><span>{{r.entry}} → <b>{{r.good}}</b></span><span>错版 {{r.bad}}</span></div></div>
    <div class="result" aria-live="polite">{{!rows.length?'没有乘积，保留初值 '+seed:rows.some(x=>x.good!==x.bad)?'第一次分歧在 k='+rows.find(x=>x.good!==x.bad).k+' 开始的块。':'这组输入还分不出两个版本。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
