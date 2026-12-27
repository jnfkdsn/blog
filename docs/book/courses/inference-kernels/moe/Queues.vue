<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const spread=ref(false),mode=ref(0)
const names=['连续区间','静态轮转','逐项领取','三项一批']
const result=computed(()=>{
 const times=[0,0,0],tasks=[[],[],[]],d=mode.value===3?3:1
 for(let q=0;q<12;q+=d){
  const p=mode.value===0?Math.floor(q/4):mode.value===1?q%3:times.indexOf(Math.min(...times))
  if(mode.value>=2){tasks[p].push({id:'',v:.25});times[p]+=.25}
  for(let j=q;j<q+d;++j){
   const v=(spread.value?j%3===0:j<4)?6:1
   times[p]+=v;tasks[p].push({id:j,v})
  }
 }
 return {times,tasks}
})
</script>
<template>
<figure class="ker queues">
<div class="panel">
 <div class="top">12 个任务在三名工作者上的执行次序</div>
 <div class="options"><button @click="spread=false" :aria-pressed="!spread">长任务相邻</button><button @click="spread=true" :aria-pressed="spread">每三项一个长任务</button></div>
 <div class="options"><button v-for="(name,i) in names" :key="name" @click="mode=i" :aria-pressed="mode===i">{{ name }}</button></div>
 <div v-for="(tasks,p) in result.tasks" :key="p">
  <div class="line">工作者 {{ p }}<small>任务 {{ tasks.filter(t=>t.v>=1).map(t=>t.id).join('、') }}</small></div>
  <div class="track"><i v-for="(t,i) in tasks" :key="i" :class="{hot:t.v===6,fee:t.v<1}" :style="{width:t.v/24*100+'%'}"></i></div>
 </div>
 <div class="answer" aria-live="polite">完工时间 {{ result.times.join('、') }}。最后一人在 {{ Math.max(...result.times) }} 完成。</div>
</div>
<figcaption>绿色长段耗时 6，灰色短段耗时 1，细线是每次动态领取的 0.25。刻度统一到 24。最早空闲者领取下一批，并列时先选编号小的工作者。</figcaption>
</figure>
</template>
<style scoped>
.track{display:flex;background:var(--vp-c-bg-soft);height:19px}
.track i{background:var(--vp-c-text-3);height:100%;border-right:1px solid var(--vp-c-bg)}
.track .hot{background:var(--ac)}
.track .fee{background:var(--amber);border:none}
.line small{color:var(--hint)}
</style>
