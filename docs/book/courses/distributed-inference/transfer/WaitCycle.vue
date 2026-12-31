<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"

const grants = [[0,0],[1,0],[0,1],[1,1]]
const choice = ref(0)
const done = ref([])
const jobs = computed(() => {
  const [p,s] = grants[choice.value]
  return [
    {id:'A', held:[1,0], need:[0,1]},
    {id:'B', held:[0,1], need:[1,0]},
    {id:'C', held:[1+p,1+s], need:[2-p,2-s]},
  ]
})
const history = computed(() => {
  const result = [grants[choice.value].map(v=>1-v)]
  for (const id of done.value) {
    const job = jobs.value.find(r=>r.id===id)
    result.push(result.at(-1).map((v,j)=>v+job.held[j]))
  }
  return result
})
const work = computed(() => history.value.at(-1))
function ready(r) {
  return !done.value.includes(r.id) && r.need.every((v,j)=>v<=work.value[j])
}
const fmt = v => '('+v.join(', ')+')'
function reset(i) {
  choice.value = i
  done.value = []
}
</script>

<template>
  <figure class="di cp ep" data-demo="WaitCycle">
    <div class="note">试分给 C 的资源（页，槽）</div>
    <div class="choose" role="group" aria-label="试分配">
      <button v-for="(g,i) in grants" :key="i" :aria-pressed="choice===i"
              @click="reset(i)">{{['不分配','给一页','给一槽','两者都给'][i]}}</button>
    </div>
    <div class="state">
      <div class="grid"><b>请求</b><b>持有</b><b>还需</b><b>模拟释放</b></div>
      <div v-for="r in jobs" :key="r.id" class="grid">
        <b>{{r.id}}</b>
        <span>{{done.includes(r.id)?'—':fmt(r.held)}}</span>
        <span>{{done.includes(r.id)?'—':fmt(r.need)}}</span>
        <button :disabled="!ready(r)" @click="done.push(r.id)" :aria-label="'完成 '+r.id">
          {{done.includes(r.id)?'已完成':ready(r)?'完成 '+r.id:'等待'}}
        </button>
      </div>
    </div>
    <div class="readout" aria-live="polite">
      空闲 {{fmt(work)}}<br>
      <span v-if="done.length===3">安全，可以按 {{done.join(' → ')}} 完成。</span>
      <span v-else-if="jobs.some(ready)">任选一条能完成的请求，观察空闲量。</span>
      <span v-else>无法保证安全。任何请求都还缺资源。</span>
    </div>
    <div class="note">试分配后 {{fmt(history[0])}}<span v-for="(id,i) in done" :key="id"> → {{id}} 完成 {{fmt(history[i+1])}}</span></div>
    <button @click="reset(choice)">重选完成顺序</button>
    <figcaption>更改 C 的申请会回到模拟起点。试试让 B 先完成，再比较只给一页和只给一槽时谁能先走。</figcaption>
  </figure>
</template>
<style scoped>
@container (max-width:410px) {
  .di .choose {display:grid;grid-template-columns:1fr 1fr}
}
.grid {display:grid;grid-template-columns:0.75fr 1fr 1fr 1.35fr;align-items:center;text-align:center;gap:4px;margin:6px 0}
.grid button {padding:5px 1px;color:var(--accent);border-color:var(--accent)}
.grid button:disabled {cursor:default;color:var(--vp-c-text-2);border-color:transparent;background:none}
@container (max-width:350px){.grid {font-size:13px}.di .state{padding:4px}}
</style>
