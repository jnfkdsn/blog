<script setup>
import { computed, ref } from 'vue'
const n=ref(5), whole=ref(false)
const cells=computed(()=>Array.from({length:n.value**2},(_,p)=>{
  const i=Math.floor(p/n.value), j=p%n.value
  return {i,j,keep:j>=i && j<i+3}
}))
</script>

<template>
  <section class="bench" aria-label="同一条带的两个枚举范围">
    <strong>同一条带的两个枚举范围</strong>
    <div class="bar"><label>n = {{n}} <input type="range" v-model.number="n" min="0" max="7"></label>
      <label><input type="checkbox" v-model="whole">遍历方阵再筛选</label></div>
    <div v-if="n" class="gridbox" :style="{'--cols':n}">
      <span v-for="p in cells" :key="p.i+'-'+p.j" :class="p.keep?'pick':whole?'warn':'muted'">{{p.keep?p.i+','+p.j:whole?'×':'·'}}</span>
    </div><small>行列从 0 开始。坐标表示写入，× 表示筛掉，· 表示未访问。</small>
    <div class="result" aria-live="polite">进入内层循环体 {{whole?n*n:cells.filter(p=>p.keep).length}} 次，写入 {{cells.filter(p=>p.keep).length}} 次。</div>
  </section>
</template>

<style scoped>
@import './board.css';

</style>
