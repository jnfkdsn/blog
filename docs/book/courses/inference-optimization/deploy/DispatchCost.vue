<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const n=ref(9),plan=ref(0)
const costs=[[0,0,3,4,5,6,7,8,9],[0,0,3,4,4,6,7,9,11]]
const table=computed(()=>{
  const c=costs[plan.value], t=[{total:0,parts:[]}]
  for(let m=1;m<=n.value;m++){
    let best={total:Infinity,parts:[]}
    for(let j=2;j<=Math.min(m,8);j++){
      const prev=t[m-j]
      if(prev.total+c[j]<best.total) best={total:prev.total+c[j],parts:[...prev.parts,j]}
    }
    t.push(best)
  }
  return t
})
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">精确覆盖请求的最小费用</div>
    <div class="controls"><button v-for="(p,i) in ['每次固定开销加行数','四行执行较省']" :key="p" :aria-pressed="i===plan" @click="plan=i">{{p}}</button></div>
    <label>待处理 {{n}} 行<input type="range" min="1" max="24" v-model.number="n"></label>
    <div class="note">2 至 8 行的单次费用依次为 {{costs[plan].slice(2).join('、')}}</div>
    <div class="stepbar"><span class="yes" v-for="(p,j) in table[n].parts" :key="j" :style="{flexGrow:p}">{{p}} 行</span></div>
    <div aria-live="polite" class="result">{{n===1?'没有精确拆分。':'最小总费用 '+table[n].total+'，一种拆法为 '+table[n].parts.join(' + ')+'。'}}</div>
  </div>
  <figcaption>费用为假设值。只允许每次调用处理 2–8 个真实位置，不等待，不补行。改变费用后，观察最优拆分何时改变。</figcaption>
</figure>
</template>
