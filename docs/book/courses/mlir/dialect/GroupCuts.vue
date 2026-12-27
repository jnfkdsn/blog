<script setup>
import { computed, ref } from 'vue'
const options=[[1,0,2],[0,1,2],[1,2],[1,0,1],[0,0,3]]
const n=ref(0)
const sizes=computed(()=>options[n.value])
const sum=computed(()=>sizes.value.reduce((x,y)=>x+y,0))
const rows=computed(()=>{
 let first=0
 return sizes.value.map(count=>{
   const values=[6,3,2].slice(first,first+count)
   const start=first
   first+=count
   return {start,end:first,text:values.join(' + ')||'空行',out:values.reduce((a,b)=>a+b,0)}
 })
})
</script>

<template>
<section class="bench" aria-label="组长和求和结果">
  <strong>输入 [6, 3, 2] · 声明了三个结果</strong>
  <div class="bar"><button v-for="(s,i) in options" :key="i" :aria-pressed="i===n" @click="n=i">[{{s.join(', ')}}]</button></div>
  <div class="flow" aria-live="polite"><div v-for="(r,i) in rows" :key="i">
    <small>第 {{i+1}} 行 · 位置 [{{r.start}}, {{r.end}})</small>
    {{r.text}} <b v-if="sum===3 && rows.length===3">→ {{r.out}}</b>
  </div></div>
  <div class="result">{{sum!==3 ? '段长合计为 '+sum+'，还有输入没有归属。' : rows.length!==3 ? '只切出两行，无法对应三个结果。' : '分组合法。返回第一行的和，得到 '+rows[0].out+'。'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
