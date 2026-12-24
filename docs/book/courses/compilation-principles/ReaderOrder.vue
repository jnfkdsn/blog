<script setup>
import { computed, ref } from 'vue'
import StorageFigure from './StorageFigure.vue'

const mode = ref(0)
const edges = computed(() => ['PC','PD','CY','CR', ...[['DR'],[],['RD']][mode.value]])
function orders(edges,prefix='',remaining='PCDYR'){
  if (!remaining) return [prefix]
  return Array.from(remaining).flatMap(id =>
    edges.some(([a,b]) => b===id && !prefix.includes(a))
      ? [] : orders(edges, prefix+id, remaining.replace(id,'')))
}
const all = computed(() => orders(edges.value))
const picked = ref('PCDRY')
const wrong = s => s.indexOf('R') < s.indexOf('D')
const detail = {
  P:'写分数 t', C:'读 t 算差值', D:'回传 t', Y:'回传差值', R:'覆盖 t'
}
function select(i) {
  mode.value=i
  picked.value=all.value.find(wrong) || 'PCDRY'
}
</script>

<template>
  <StorageFigure>
    <div>固定 P → C、P → D、C → Y、C → R</div>
    <div class="controls">
      <button v-for="(label,i) in ['D → R','不规定先后','R → D']" :key="label"
        type="button" :aria-pressed="mode===i" @click="select(i)">{{label}}</button>
    </div>
    <div>允许 {{all.length}} 种次序，其中 {{all.filter(wrong).length}} 种传回了错误的分数。</div>
    <div class="controls sequences">
      <button v-for="s in all" :key="s" type="button" :aria-pressed="picked===s"
        @click="picked=s">{{s}} {{wrong(s)?'×':'✓'}}</button>
    </div>
    <div class="grid actions">
      <span v-for="(id,i) in picked.split('')" :key="id"
        :class="{selected:id==='R'||id==='D'}"><b>{{i+1}}. {{id}}</b><br>{{detail[id]}}</span>
    </div>
    <div class="note" aria-live="polite">
      <div>差值　[0, −4, −2]</div>
      <div :class="{warning:wrong(picked)}">分数　{{wrong(picked)?'[9, 9, 9]，D 读到覆盖后的版本':'[3, −1, 1]，D 先读走原分数'}}</div>
    </div>
    <figcaption>点击次序看具体执行。每项任务一次做完，高亮分数的回传和覆盖。× 表示未按要求交付。</figcaption>
  </StorageFigure>
</template>
<style scoped>
.sequences button{font-family:var(--vp-font-family-mono);letter-spacing:.05em}
.actions{grid-template-columns:repeat(5,minmax(0,1fr));font-size:13px}
.actions span{line-height:1.45}
@media(max-width:480px){.actions{font-size:12px}}
</style>
