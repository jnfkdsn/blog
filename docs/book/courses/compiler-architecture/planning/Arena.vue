<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const gap=ref(true),step=ref(4)
const pos=computed(()=>gap.value?'ABC':'ACB')
const cells=computed(()=>Array.from({length:17},(_,k)=>{
  const v=pos.value[Math.floor(k/4)]
  const start=gap.value?12:8
  if(step.value===5 && k>=start && k<start+5) return 'D'
  if(!v || (v==='B' && step.value>=4)||'ABC'.indexOf(v)>=step.value)return '·'
  return v
}))
</script>

<template>
  <Panel title="总空闲量相同，最长连续空间不同">
    <div class="switches">
      <button :aria-pressed="gap" @click="gap=true">按到达顺序排紧</button>
      <button :aria-pressed="!gap" @click="gap=false">提前为 C 留位</button>
    </div>
    <div class="rail">
      <button v-for="(v,i) in ['放 A','放 B','放 C','归还 B','放 D']" :key="i" :aria-pressed="step===i+1" @click="step=i+1">{{v}}</button>
    </div>
    <div class="sub">低址在左，竖线右侧超出 13 格容量。</div>
    <div class="cells">
      <span v-for="(v,i) in cells" :key="i" :class="{mark:v!=='·',alert:v==='D'&&i>=13}">{{v}}</span>
    </div>
    <div class="note" aria-live="polite">{{step < 4?'A、B、C 各需四格。':step===4?(gap?'空出 4 + 1 格，最长连续 4 格。':'末尾 5 格全部相连。'):gap?'D 放到偏移 12，超出上限 4 格。':'D 从偏移 8 开始，13 格刚好用满。'}}</div>
  </Panel>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(17,minmax(0,1fr));gap:2px;text-align:center;margin:14px 0 20px;font-size:.8rem}.cells span{padding:6px 0;background-color:var(--vp-c-bg)}.cells span:nth-child(14){box-shadow:-2px 0 var(--vp-c-text-1)}.cells span.mark{background:var(--art-tone)}.cells span.alert{background:var(--vp-c-warning-soft)}
</style>
