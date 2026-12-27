<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const m=ref(16)
const cases=[['均匀',Array(16).fill(16)],['集中',[112,80,64,...Array(13).fill(0)]],['分散尾块',[...Array(8).fill(17),...Array(8).fill(15)]]]
const stats=computed(()=>cases.map(([name,h])=>{
 const blocks=h.reduce((s,n)=>s+Math.ceil(n/m.value),0)
 return {name,blocks,h,pad:blocks*m.value}
}))
</script>
<template>
<figure class="ker tiles">
<div class="panel">
 <div class="top">256 次分派的行槽分布<span class="label">每个行块有 8 个列块</span></div>
 <div class="options"><button v-for="b in [8,16,32,64]" :key="b" :aria-pressed="b===m" @click="m=b">块高 {{ b }}</button></div>
 <div class="label">绿色为有效行，斜线为各专家最后一块的空位</div>
 <div v-for="d in stats" :key="d.name" class="graph">
  <div class="line"><b>{{ d.name }}</b><span>{{ d.blocks }} 行块 · {{ d.blocks*8 }} 个任务</span></div>
  <div class="row">
   <div v-for="(n,i) in d.h" :key="i" :style="{flex:Math.ceil(n/m)*m}" :title="'专家 '+i+' 有 '+n+' 行'"><i v-if="n" :style="{width:100*n/(Math.ceil(n/m)*m)+'%'}"></i></div>
  </div>
  <div class="label">256 / {{ d.pad }} 行 · {{ (25600/d.pad).toFixed(1) }}% 有效</div>
 </div>
 <div class="answer" aria-live="polite">分散尾块比均匀分配多 {{ (stats[2].blocks-stats[0].blocks)*8 }} 个任务。{{ m===32 || m===64 ? '17 行也能放进一个行块。' : '17 行比 16 行需要多一个行块。' }}</div>
</div>
<figcaption>每条横带按本批总槽数归一化，白缝分隔非空专家。调节块高时同时比较任务数和有效比例。</figcaption>
</figure>
</template>
<style scoped>
.row{display:flex;background:var(--vp-c-bg-soft);height:26px}
.row div{min-width:0;background:repeating-linear-gradient(120deg,var(--warm) 0 2px,var(--amber) 3px 4px)}
.row i{display:block;background:var(--ac);height:100%;border-left:1px solid var(--vp-c-bg)}
.graph{margin:13px 0}
</style>
