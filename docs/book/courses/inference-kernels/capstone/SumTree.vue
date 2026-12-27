<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const mode=ref(0)
const names=['顺序累加','相邻成对','先消去大数']
const f=Math.fround, a=2**24
const rows=computed(()=>[
 [['A + 1',f(a+1)],['上项 − A',f(f(a+1)-a)],['上项 + 1',f(f(f(a+1)-a)+1)]],
 [['A + 1',f(a+1)],['−A + 1',f(-a+1)],['两项相加',f(f(a+1)+f(-a+1))]],
 [['A − A',0],['1 + 1',2],['两项相加',2]]
][mode.value])
</script>
<template>
<figure class="ker cs-sumtree">
 <div class="panel">
  <div class="top">同样四个 FP32 加数<span class="label">A = 16 777 216</span></div>
  <div class="options"><button v-for="(s,i) in names" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
<div v-for="([s,n],i) in rows" :key="i" class="line" :class="{lost:i===0&&mode!==2}"><span>{{s}}</span><b>{{n}}</b></div>
  <div class="answer" aria-live="polite">精确和为 2，当前结果为 {{rows[2][1]}}。{{mode!==2?'第一项在舍入时丢掉了 1。':'相消在舍入前就已完成。'}}</div>
 </div>
 <figcaption>逐次加法用 Math.fround 舍入。第二种安排缩短了最长路径，仍然没有恢复精确结果。</figcaption>
</figure>
</template>
<style scoped>
.line{background:var(--vp-c-bg-soft);padding:6px 10px;border-radius:5px}.lost{color:var(--amber);background:var(--warm)}
</style>
