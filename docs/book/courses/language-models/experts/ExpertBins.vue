<script setup>
import { ref, computed } from 'vue'
import './figures.css'
const capacity = ref(3), reverse = ref(false)
const view = computed(() => {
  const names = reverse.value ? 'FEDCBA' : 'ABCDEF'
  const pairs = ['01','02','01','03','02','13']
  const groups = [0,1,2,3].map(e => [...names].filter(n => pairs[n.charCodeAt(0)-65].includes(String(e))))
  const lost = groups.flatMap(rows => rows.slice(capacity.value))
  return {groups, lost, empty: 4*capacity.value - 12 + lost.length}
})
</script>
<template>
  <figure class="exp-figure">
    <strong>四位专家接收同一批的十二次调用</strong>
    <div class="controls">
      <button v-for="c in [3,4,5]" :key="c" :aria-pressed="capacity===c" @click="capacity=c">容量 {{c}}</button>
      <button :aria-pressed="reverse" @click="reverse=!reverse">倒序接收</button>
    </div>
    <div aria-live="polite">
      <div v-for="(rows,i) in view.groups" :key="i" class="strip bins">
        <span>专家 {{i}}</span>
        <span v-for="n in 5" :key="n" class="tile" :class="{on:rows[n-1]&&n<=capacity,near:rows[n-1]&&n>capacity,unused:n>capacity&&!rows[n-1]}">
          {{rows[n-1] ? rows[n-1]+(n>capacity?'×':'') : n<=capacity?'空':''}}
        </span>
      </div>
      <div class="summary">已接收 {{12-view.lost.length}} 次 · 空 {{view.empty}} 格 · 溢出 {{view.lost.length}} 次</div>
      <div>{{view.lost.length ? '专家 0 还要处理 '+view.lost.join('、')+'。' : '所有原始选择都能完成。'}}</div>
    </div>
    <figcaption>每格是一条调用。× 表示超出容量，仍列在原专家旁。改变到达顺序不会改变每行申请的两位专家。</figcaption>
  </figure>
</template>
<style scoped>
.bins{grid-template-columns:3.3rem repeat(5,minmax(0,1fr));align-items:center}
.unused{visibility:hidden}
</style>
