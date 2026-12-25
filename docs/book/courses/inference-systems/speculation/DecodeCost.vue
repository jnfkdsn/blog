<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
import record from '../../../../../examples/inference-systems/results/speculation/pair.json'
const key=ref('0')
const labels={'0':'颜色列表','1':'山谷描写','0,1,2,3':'四条一起'}
const names={base0:'逐词',model1:'小模型 × 1',model3:'小模型 × 3',lookup3:'历史匹配'}
const rows=computed(()=>Object.entries(record.cases[key.value]).map(([k,rec])=>{
  const [,total,,a,b,c]=[...rec.samples].sort((x,y)=>x[1]-y[1])[2]
  return {name:names[k],n:rec.trace.length,accepted:rec.trace.flat().reduce((s,x)=>s+x.accepted,0),ms:total/1000,parts:[a,b,c,total-a-b-c].map(t=>t/1000)}
}))
const limit=computed(()=>Math.max(...rows.value.map(r=>r.ms)))
</script>

<template>
  <figure class="restore-fig">
    <div class="opts"><button v-for="(v,k) in labels" :key="k" :aria-pressed="key===k" @click="key=k">{{v}}</button></div>
    <div v-for="row in rows" :key="row.name" class="measure">
      <div><b>{{row.name}}</b>　{{row.ms.toFixed(1)}} ms</div>
      <div class="linebox"><i v-for="(p,j) in row.parts" :key="j" :style="{width:(p/limit*100)+'%',background:['var(--sand)','var(--sea)','var(--blue)','var(--vp-c-text-2)'][j]}"/></div>
      <div>{{row.n}} 轮，接受 {{row.accepted}} 项</div>
      <small>起草 {{row.parts[0].toFixed(1)}} · 验证 {{row.parts[1].toFixed(1)}} · 提交 {{row.parts[2].toFixed(1)}}</small>
    </div>
    <figcaption>各方法五次解码的中间一次，按耗时排序。棕色起草，青色验证，蓝色提交，灰色为段间时间。切换输入后按本组最长时间缩放，单位为毫秒。</figcaption>
  </figure>
</template>

<style scoped>
.measure{margin-top:.78rem}.linebox{display:flex;border-radius:4px;overflow:hidden;background:var(--vp-c-divider);margin:.2rem 0;height:13px}small{font-size:.82rem}
</style>
