<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const b=ref(4),reverse=ref(false)
const bins=computed(()=>{
 let base=0
 return [[1,4,9],[],[2],[0,3,6,8],[5,7]].map((rows,e)=>{
  const start=base
  if(reverse.value)rows.reverse()
  const n=rows.length
  while(rows.length%b.value)rows.push(null)
  base+=rows.length
  return {rows,start,e,n,end:base}
 })
})
</script>
<template>
<figure class="ker slots">
 <div class="panel">
  <div class="top">按专家对齐的分派表<span class="label">格内是分派编号</span></div>
  <div class="options"><button v-for="i of [1,2,4,8]" :key="i" @click="b=i" :aria-pressed="i===b">{{ i }} 行块</button>
  <button :aria-pressed="reverse" @click="reverse=!reverse">反向散布</button></div>
  <div v-for="g in bins" :key="g.e" class="band">
   <span>专家 {{ g.e }}　[{{ g.start }}, {{ g.end }})</span>
   <div class="cells"><span v-for="(v,i) in g.rows" :key="i" :class="{pad:v===null,first:i%b===0}">{{ v??'·' }}</span><small v-if="!g.n">空组</small></div>
  </div>
  <div class="answer" aria-live="polite">10 次分派，使用 {{ bins[4].end }} 个槽位。分派 0 在物理行 {{ bins[3].start+bins[3].rows.indexOf(0) }}，分派 1 在物理行 {{ bins[0].rows.indexOf(1) }}。</div>
 </div>
 <figcaption>竖线标出块首，点代表无效槽。反向散布改变组内次序，所有组的起点保持不变。</figcaption>
</figure>
</template>
<style scoped>
.band,.cells{display:flex;align-items:center;flex-wrap:wrap;gap:3px}
.band{margin:9px 0}
.band>span{width:132px;font-size:13px}
.cells span{width:22px;line-height:23px;text-align:center;background:var(--tile);color:var(--ac);font-weight:bold}
.cells span.pad{color:var(--hint);background:var(--vp-c-bg-soft)}
.cells span.first{border-left:2px solid var(--ac)}
.cells small{color:var(--hint)}
</style>
