<script setup>
import { computed, ref } from 'vue'
import StorageFigure from './StorageFigure.vue'
const row=ref(3), col=ref(2)
const cells=computed(()=>Array.from({length:12},(_,i)=>Math.floor(i/4)*row.value+(i%4)*col.value))
const pair=computed(()=>{
  for(const [i,v] of cells.value.entries()){
    const k=cells.value.indexOf(v)
    if(k<i)return {a:k,b:i,v}
  }
  return null
})
const coord=k=>'('+Math.floor(k/4)+', '+k%4+')'
</script>
<template>
  <StorageFigure>
    <div>3 × 4 的视图 · 每格显示元素位置</div>
    <div class="grid cells">
      <span v-for="(v,k) in cells" :key="k" :class="{selected:pair && (k===pair.a || k===pair.b)}">{{v}}</span>
    </div>
    <label>行步长 {{row}}<input type="range" min="0" max="6" v-model.number="row"></label>
    <label>列步长 {{col}}<input type="range" min="0" max="6" v-model.number="col"></label>
    <div aria-live="polite" class="note">
      <b>{{new Set(cells).size}}</b> 个不同位置。
      <span v-if="pair">例如 {{coord(pair.a)}} 和 {{coord(pair.b)}} 都用位置 {{pair.v}}。</span>
      <span v-else>每一格都有自己的位置。</span>
    </div>
    <figcaption>假定底层空间足够大，起点为 0。发生重叠时只标出第一对。</figcaption>
  </StorageFigure>
</template>
<style scoped>.cells{grid-template-columns:repeat(4,1fr)}</style>
