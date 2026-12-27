<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
import trace from './times.json'
const key=ref('even'),method=ref('stripe'),p=ref(0)
const view=computed(()=>{
 const data=trace[key.value][method.value]
 const end=Math.max(...data.map(t=>t[3]))
 const at=Array.from({length:24},()=>[]),last=[]
 data.forEach(([w,e,a,z],j)=>{
  at[w].push({e,j,a,z})
  if(z===end)last.push(j)
 })
 return {end,last,at}
})
</script>
<template>
<figure class="ker timeline">
<div class="panel">
 <div class="top">CUDA 实测的工作者时间线<span class="label">第一次记录 · 纳秒</span></div>
 <div class="options"><button v-for="(name,k) of {even:'均匀',few:'集中',split:'分散尾块'}" :key="k" @click="key=k" :aria-pressed="key===k">{{ name }}</button></div>
 <div class="options"><button v-for="(name,m) of {range:'连续',stripe:'轮转',claim1:'领一项',claim4:'领四项'}" :key="m" @click="method=m" :aria-pressed="method===m">{{ name }}</button></div>
 <div class="line label">0<span>点选行查看任务号</span>{{ view.end }} ns</div>
 <button v-for="(row,w) of view.at" :key="w" class="task" :aria-label="'工作者 '+w" :aria-pressed="w===p" @click="p=w">
  {{ w }}<span><i v-for="t in row" :key="t.j" :class="{last:t.z===view.end}" :style="{left:t.a/view.end*100+'%',width:(t.z-t.a)/view.end*100+'%'}"></i></span>
 </button>
 <div class="answer" aria-live="polite">最晚结束的任务为 {{ view.last.join('、') }}。<br>工作者 {{ p }} 的任务号依次为 {{ view.at[p].map(t=>t.j).join('、')||'空' }}。<br>对应专家为 {{ view.at[p].map(t=>t.e).join('、')||'空' }}。</div>
</div>
<figcaption>横轴从首个任务开始到最后的结束读数，每次切换重新缩放。斜纹为最后结束的任务。领取和判空在记录区间外。</figcaption>
</figure>
</template>
<style scoped>
.task{display:grid;grid-template-columns:22px 1fr;align-items:center;text-align:left;width:100%;font:12px/18px var(--vp-font-family-mono);color:var(--hint)}
.task span{position:relative;height:11px;background:var(--vp-c-bg-soft)}
.task i{position:absolute;height:100%;top:0;background:var(--ac);opacity:.66;border-left:1px solid var(--vp-c-bg)}
.task[aria-pressed=true]{color:var(--ac);font-weight:bold;background:var(--tile)}
.task[aria-pressed=true] i{opacity:1}
.task i.last{opacity:1;background:repeating-linear-gradient(135deg,var(--amber) 0 3px,var(--warm) 3px 5px)}
@media(max-width:560px){.task{line-height:23px}.task span{height:14px}}
</style>
