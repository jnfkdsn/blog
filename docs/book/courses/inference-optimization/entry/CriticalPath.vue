<script setup>
import {ref,computed} from 'vue'
import './diagrams.css'
const mode=ref(0),q=ref(4),w=ref(2)
const plan=computed(()=>{
 const a=mode.value===2?6:0,b=mode.value===1?q.value:0
 const join=Math.max(a+q.value,b+6+w.value)
 return [['Q 投影',a,q.value],['K、V 投影',b,6],['写槽',b+6,w.value],['分页注意力',join,5],['输出投影',join+5,3]]
})
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">相同的计算，三种执行次序</div>
  <div class="controls"><button v-for="(t,i) in ['投影并行','先算 Q','先算 K、V']" :aria-pressed="mode===i" @click="mode=i">{{t}}</button></div>
  <label>Q 投影用时 {{q}}<input type="range" min="1" max="10" step="1" v-model.number="q"></label>
  <label>写槽用时 {{w}}<input type="range" min="1" max="6" step="1" v-model.number="w"></label>
  <div v-for="r in plan" class="step">
   <span>{{r[0]}}</span><div class="lane"><i :style="{left:r[1]/30*100+'%',width:r[2]/30*100+'%'}"></i></div><span>{{r[1]}}–{{r[1]+r[2]}}</span>
  </div>
  <div class="result" aria-live="polite">Q 在 {{plan[0][1]+q}} 完成，写槽在 {{plan[2][1]+w}} 完成。注意力最早从 {{plan[3][1]}} 开始，输出在 <b>{{plan[4][1]+3}}</b> 完成。</div>
 </div>
 <figcaption>横轴固定为 0–30 个假设时间单位。后两种安排让两项投影互斥，允许写槽与 Q 并行。拖动滑块观察汇合点会不会移动。</figcaption>
</figure>
</template>
<style scoped>
.step{display:grid;grid-template-columns:6em minmax(0,1fr) 3.5em;gap:5px;align-items:center;margin-top:7px;font-size:13px}
.step span:last-child{text-align:right}
.step .lane i{background:var(--vp-c-brand-2)}
.step:nth-last-child(2) .lane i,.step:nth-last-child(3) .lane i{background:var(--vp-c-warning-1)}
</style>
