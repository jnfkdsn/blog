<script setup>
import { computed, ref } from 'vue'
const mode=ref(0)
const names=['正确偏移','漏掉末块','末块左移一列']
const grid=computed(()=>Array.from({length:15},(_,p)=>{
  const i=Math.floor(p/5), j=p%5
  return [[0,0,2,3],[0,3,2,2],[2,0,1,3],[2,mode.value===2?2:3,1,2]]
    .flatMap(([r,c,h,w],k)=>k===3&&mode.value===1?[]:i>=r&&i<r+h&&j>=c&&j<c+w?['ABCD'[k]]:[])
}))
</script>

<template>
  <section class="bench" aria-label="为每个输出位置分配写者">
    <strong>为每个输出位置分配写者</strong>
    <div class="bar"><button v-for="(n,i) in names" :key="n" @click="mode=i" :aria-pressed="mode===i">{{n}}</button></div>
    <div class="gridbox" style="--cols:5">
      <span v-for="(cells,p) in grid" :key="p" :class="cells.length===1?'pick':cells.length?'warn':''">{{cells.join('+')||'原值'}}</span>
    </div>
    <small>A、B、C、D 依次代表 (0,0)、(0,1)、(1,0)、(1,1) 四个执行者。加号只表示两个写者。</small>
    <div class="result" aria-live="polite">{{grid.filter(c=>!c.length).length}} 格无人更新，{{grid.filter(c=>c.length>1).length}} 格冲突。{{['每格恰写一次。','右下仍为初值。','更新总数仍为 15，却有一格冲突、一格遗漏。'][mode]}}</div>
  </section>
</template>

<style scoped>
@import './board.css';

</style>
