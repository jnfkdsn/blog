<script setup>
import {computed,ref} from 'vue'
import './panels.css'
const mode = ref(0)
const choices = ['有效配对','各算矩形','补齐批次','先拼后遮']
const grid = computed(() => {
  const rows = mode.value === 2 ? [4, -1, -1, -1, -1, 0, 1, 2, 3, 4] : [4, 0, 1, 2, 3, 4]
  return rows.map((pos,i) => {
    const a = i < rows.length - 5
    return {
      name: pos < 0 ? '补行' : (a ? 'A' : 'B') + pos,
      cells: Array.from({length:10},(_,j)=>{
        if (a !== (j < 5)) return mode.value === 3 ? 'extra' : 'skip'
        if (pos >= j%5) return 'use'
        return mode.value === 0 ? 'skip' : 'extra'
      })
    }
  })
})
const extra = computed(()=>grid.value.flatMap(r=>r.cells).filter(c=>c==='extra').length)
</script>
<template>
  <figure class="perf work-grid">
    <div class="sheet">
      <div class="opts" role="group" aria-label="选择注意力计算矩形">
        <button v-for="(label,i) in choices" :key="i" type="button" :aria-pressed="mode===i" @click="mode=i">{{label}}</button>
      </div>
      <div class="matrix" aria-hidden="true">
        <small>Q／K</small>
        <b v-for="i in 10" :key="i">{{i<=5?'A':'B'}}{{(i-1)%5}}</b>
        <template v-for="(row,i) in grid" :key="i">
          <b>{{row.name}}</b>
          <span v-for="(v,j) in row.cells" :key="j" :class="v">{{v==='use'?'●':v==='extra'?'×':''}}</span>
        </template>
      </div>
      <div class="line" aria-live="polite"><b>● 有效 20</b><span>× 额外 {{extra}}</span><output>合计 {{20+extra}} 对</output></div>
      <div class="note">{{['A4 能看到 A0 到 A4。B 的五行依次能看到一至五个键。','B 的矩形中，多算了右上角十个未来位置。','A 多出四个查询行，各算五项。B 仍多算十项。','跨请求多出 5 + 25 项，B 内部还多算了十项。'][mode]}}</div>
    </div>
    <figcaption>每行是一条查询，每列是一个键。切换计算方式，观察哪些分数被算出后又被丢弃。空白表示不计算。</figcaption>
  </figure>
</template>
<style scoped>
.matrix{display:grid;grid-template-columns:3em repeat(10,minmax(0,1fr));text-align:center;align-items:center;gap:3px;margin:14px 0;font-size:13px}
.matrix b{font-weight:550}
.matrix span{border-radius:3px;background:var(--vp-c-bg);height:27px;line-height:27px}
.matrix .use{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.matrix .extra{color:var(--vp-c-warning-1);background:var(--vp-c-warning-soft);font-weight:700}
@media(max-width:460px){.work-grid .opts{display:grid;grid-template-columns:1fr 1fr}.matrix{font-size:11px;gap:2px;grid-template-columns:2.6em repeat(10,minmax(0,1fr))}.matrix span{height:22px;line-height:22px}}
</style>
