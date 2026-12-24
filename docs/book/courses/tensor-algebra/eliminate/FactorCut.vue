<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const axes=['ij','jk','kl','lm'], names='ABCD'
const selected=ref([1,2])
function toggle(i){
  if(!selected.value.includes(i)) selected.value.push(i)
  else if(selected.value.length>1) selected.value=selected.value.filter(n=>n!==i)
}
const bound=computed(()=>{
  const inner=axes.filter((_,n)=>selected.value.includes(n)).join('')
  const outer=axes.filter((_,n)=>!selected.value.includes(n)).join('')
  return [...'ijklm'].filter(s=>inner.includes(s)).map(s=>({s,usage:'im'.includes(s)?'输出':outer.includes(s)?'外部':'求和'}))
})
</script>
<template>
 <figure class="ta-figure">
  <figcaption>选中一组因子，检查它和外部共用的指标</figcaption>
  <div class="ta-bar">
   <button v-for="(ab,i) in axes" :key="i" @click="toggle(i)" :disabled="selected.length===1 && selected.includes(i)" :aria-pressed="selected.includes(i)">{{ names[i] }}<sub>{{ ab }}</sub></button>
  </div>
  <div class="ta-row">
   <div v-for="d in bound" :key="d.s" class="ta-cell" :class="d.usage==='求和'?'ta-alt':'ta-hit'">
    <b>{{d.s}}</b><small>{{ d.usage }}</small>
   </div>
  </div>
  <div class="ta-note" aria-live="polite">保留 {{ bound.filter(d=>d.usage!=='求和').map(d=>d.s).join(', ') }}。{{bound.some(d=>d.usage==='求和')?'橙色标签可以在选中部分内部求和。':'当前只能相乘，没有能提前消去的标签。'}}</div>
 </figure>
</template>
