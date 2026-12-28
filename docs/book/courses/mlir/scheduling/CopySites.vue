<script setup>
import { computed, ref } from 'vue'
const k=ref(0)
const blocks=[[0,0,2,3],[0,3,2,2],[2,0,1,3],[2,3,1,2]]
const offsets=computed(()=>{
  const [r,c,h,w]=blocks[k.value]
  return Array.from({length:h*w},(_,i)=>(r+Math.floor(i/w))*5+c+i%w)
})
</script>

<template>
  <section class="bench" aria-label="沿四次调用核对初值矩阵的偏移">
    <strong>沿四次调用核对初值矩阵的偏移</strong>
    <div class="bar"><button v-for="x in 4" :key="x" :aria-pressed="x-1===k" @click="k=x-1">第 {{x}} 次</button></div>
    <small>格内为源元素的偏移，四个块中实际读出的数均为 5。</small>
    <div class="gridbox" style="--cols:5">
      <span v-for="p in 15" :key="p" :class="{pick:offsets.includes(p-1)}">{{p-1}}</span>
    </div>
    <div class="result" aria-live="polite">源偏移 {{offsets[0]}}，按逻辑行序取 {{offsets.join('、')}}，共 {{offsets.length}} 项。</div>
  </section>
</template>

<style scoped>
@import './board.css';

</style>
