<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const mode=ref(2),tiles=ref(5)
const labels=['完整输出块','Split-K · 四份','Stream-K']
const work=computed(()=>{
 const a=[[],[],[],[]],n=8*tiles.value
 for(let j=0;j<n;j++){
   const w=mode.value===0?Math.floor(j/8)%4:mode.value===1?Math.floor(j/2)%4:Math.floor(((j+1)*4-1)/n)
   a[w].push(Math.floor(j/8))
 }
 return a
})
const length=computed(()=>Math.max(...work.value.map(r=>r.length)))
const pieces=computed(()=>work.value.reduce((s,a)=>s+new Set(a).size,0))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">四个执行位置分摊 K 迭代 <span class="label">每块 8 步</span></div>
<div class="options"><button v-for="(l,i) in labels" @click="mode=i" :aria-pressed="i===mode">{{l}}</button></div>
<label class="line">输出块 {{tiles}} <input type="range" min="4" max="8" v-model.number="tiles"></label>
<div class="tasks" v-for="(row,r) in work" :aria-label="'执行位置 '+r"><span v-for="j in 16" :class="[j>length?'after':'','s'+(row[j-1]??'')]">{{row[j-1]}}</span></div>
<div class="metrics"><span>总步数<b>{{tiles*8}}</b></span><span>理想用时<b>{{length}} 步</b></span><span>结果片段<b>{{pieces}}</b></span></div>
<div class="answer" aria-live="polite">{{labels[mode]}} 有 {{4*length-tiles*8}} 格空闲。每个输出最终只要一份，共需再合并 {{pieces-tiles}} 份。</div>
</div><figcaption>各行从左到右执行，格内数字是输出块号。空格只计到最长一行结束。假设四个等速位置，忽略交接、归约与流水启停。</figcaption></figure>
</template>
<style scoped>
.ker .metrics{grid-template-columns:repeat(3,1fr)}.tasks .after{visibility:hidden}.tasks{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin:3px 0}
.tasks span{display:block;height:27px;text-align:center;border-radius:3px;font-size:12px;line-height:27px;background:var(--vp-c-bg-soft)}
.tasks .s0,.tasks .s4{background:var(--tile);color:var(--ac)}
.tasks .s1,.tasks .s5{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1)}
.tasks .s2,.tasks .s6{background:var(--vp-c-tip-soft);color:var(--vp-c-tip-1)}
.tasks .s3,.tasks .s7{background:var(--vp-c-danger-soft);color:var(--vp-c-danger-1)}
</style>
