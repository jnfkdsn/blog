<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const at=ref(5)
const rows=computed(()=>{
 const a=at.value,last=Math.max(6,a)
 return [
  ['全批等待',[a,a+3],a+6,a+6],
  ['等齐专家',[0,a],a+3,a+3],
  ['拆分专家',[0,3,last],6,last+3]
 ]
})
</script>
<template>
<figure class="ker arrival">
<div class="panel">
 <div class="top">一条计算流的三种安排<span class="label">每块耗时 3</span></div>
 <label class="line">最后一段到达时刻<input type="range" min="3" max="10" v-model.number="at"><b>{{ at }}</b></label>
 <div class="axis"><span v-for="i in [0,4,8,12,16]" :key="i">{{ i }}</span></div>
 <div v-for="[label,tasks,early,end] of rows" :key="label">
  <div class="track">
   <span v-for="(t,i) in tasks" :key="t" :style="{left:t/16*100+'%'}" :class="{one:i}">{{ i===0?'AB':tasks.length===2?'全':i===1?'AC':'BD' }}</span>
   <i :style="{left:at*100/16+'%'}"></i>
  </div>
  <div class="line"><b>{{ label }}</b><span>A、C 在 {{ early }}，B、D 在 {{ end }} 就绪</span></div>
 </div>
 <div class="answer" aria-live="polite">与等齐专家相比，拆分使 A、C 提早 {{ at-3 }}，{{ at<6?'整批延后 '+(6-at):'整批完成时间不变' }}。</div>
</div>
<figcaption>第一块计算专家 0，浅色块计算专家 1，“全”表示它的四行合算。竖线是最后一段到达时刻。仅模拟就绪依赖。</figcaption>
</figure>
</template>
<style scoped>
.axis{display:flex;justify-content:space-between;color:var(--hint);font-size:12px}
.track{position:relative;background:var(--vp-c-bg-soft);height:26px;margin-top:13px}
.track i{position:absolute;border-left:2px dashed var(--amber);top:-4px;bottom:-4px}
.track span{position:absolute;width:18.75%;height:100%;text-align:center;line-height:26px;background:var(--ac);color:var(--vp-c-bg);font-weight:bold;border-right:1px solid var(--vp-c-bg)}
.track .one{background:var(--tile);color:var(--ac)}
.line span{font-size:13px}
</style>
