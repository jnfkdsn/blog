<script setup lang="ts">
import { ref, computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const choices = ['普通迭代','立即拓宽','延迟两次','阈值 12','阈值 12、13','阈值 16']
const mode = ref(3)
const rows = computed(() => {
  const rules = [[],[],[],[12],[12,13],[16]][mode.value]
  const out: number[][] = []
  let h = 0
  for (let k=0;k<10;k++) {
    const b = Math.min(9,h)
    const y = Math.max(b+4,h)
    const n = mode.value===0 || (mode.value===2 && k<2) || y===h ? y : (rules.find(t=>t>=y) ?? Infinity)
    out.push([h,b,b+4,n])
    if (n===h) break
    h=n
  }
  return out
})
const fmt = (v:number) => v===Infinity ? '+∞' : v
</script>
<template>
  <StudyFigure label="循环头的上界怎样变化">
    <div class="controls">
      <button v-for="(name,i) in choices" :key="name" :aria-pressed="i===mode" @click="mode=i">{{name}}</button>
    </div>
    <div class="sheet">
      <div class="row head"><span>旧上界</span><span>进循环体</span><span>加 4 后</span><span>新上界</span></div>
      <div class="row" v-for="(r,i) in rows" :key="i">
        <span v-for="(v,k) in r" :class="{value:k===3, jump:k===3 && v>Math.max(r[0],r[2])}" :key="k">{{fmt(v)}}</span>
      </div>
    </div>
    <div class="hint" aria-live="polite">第三列不超过第一列时停止。带圈的数字是拓宽外推的结果。稳定时 H 为 [0, {{fmt(rows[rows.length-1][3])}}]。</div>
  </StudyFigure>
</template>
<style scoped>
.row{display:grid;grid-template-columns:1fr 1.25fr 1fr 1fr;align-items:center;text-align:center;padding:5px 0}
.head{font-size:13px;color:var(--muted);border-bottom:1px solid var(--line)}
.jump{outline:1px solid var(--ink);border-radius:20px;background:var(--wash)}
</style>
