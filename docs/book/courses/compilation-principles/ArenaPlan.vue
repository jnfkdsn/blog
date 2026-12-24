<script setup>
import { computed, ref } from 'vue'
import StorageFigure from './StorageFigure.vue'
const stage = ref(4)
const actions = ['取 p','取 q','取 r','还 q','取 s']
const sizes = {p:2,q:4,r:2,s:5}
const acquiredAt = {p:0,q:1,r:2,s:4}
const issued = computed(() => Object.keys(sizes).filter(x => acquiredAt[x] <= stage.value))
const active = computed(() => issued.value.filter(x => !(x==='q' && stage.value>=3)))
const live = computed(() => active.value.reduce((total,x)=>total+sizes[x],0))
function layout(plan) {
  return plan.map((starts,k) => {
    const extent = Math.max(...issued.value.map(x => starts[x]+sizes[x]))
    const cells = Array.from({length:13}, (_,i) =>
      active.value.find(x => starts[x]<=i && i<starts[x]+sizes[x]) || (i<extent?'·':''))
    return {label:k?'预先安排位置':'按需取最左空段',cells,extent}
  })
}
const plans = computed(() => layout([{p:0,q:2,r:6,s:8},{p:0,q:4,r:2,s:4}]))
const notes = [
  '两种安排都把 p 放在开头两格。',
  '第二种安排预先为 r 留出两格，因此 q 从位置 4 开始。',
  '同样占满八格，但 q 的右边是否还有 r，决定了接下来能否向右扩展。',
  '两边都空出四格。试为 s 找连续五格，可以越过原来八格的末端。',
  '第一种安排空出的四格被 r 隔住。第二种只需再增加一格。'
]
</script>
<template>
  <StorageFigure>
    <div class="controls">
      <button v-for="(label,i) in actions" :key="label" type="button"
        :aria-pressed="i===stage" @click="stage=i">{{label}}</button>
    </div>
    <div class="grid cells labels"><span v-for="i in 13" :key="i">{{i-1}}</span></div>
    <div v-for="plan in plans" :key="plan.label">
      <div class="grid cells">
        <span v-for="(name,i) in plan.cells" :key="i" :class="name || 'unused'">{{name}}</span>
      </div>
      <div class="key">{{plan.label}}　范围 {{plan.extent}} 格</div>
    </div>
    <div class="note" aria-live="polite">
      <b>活跃 {{live}} 格。</b>{{notes[stage]}}
    </div>
    <figcaption>点一次申请或归还，比较同一时刻的两种安排。圆点表示范围内的空位，虚框在当前范围之外。已经放好的对象没有移动。</figcaption>
  </StorageFigure>
</template>
<style scoped>
.cells{grid-template-columns:repeat(13,minmax(0,1fr));gap:2px}
.cells span{padding:6px 0}
.cells .p,.cells .r{background:var(--soft);color:var(--accent)}
.cells .s{background:var(--vp-c-tip-soft);color:var(--vp-c-tip-1);font-weight:650}
.cells .q{background:var(--vp-c-warning-soft);color:var(--warn)}
.cells .unused{background:none;border:1px dashed var(--rule)}
.labels span{background:none;color:var(--vp-c-text-2);font-size:12px;padding:2px 0}
.key{font-size:13px;margin:3px 0 12px}
</style>
