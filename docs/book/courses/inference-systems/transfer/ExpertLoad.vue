<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const routes = [[30,18,5,14],[30,20,1,7],[25,4,13,24],[17,21,27,30],[2,21,12,25],[2,31,19,7],[17,20,27,14],[24,20,30,2]]
const same = ref(false)
const start = ref(0)
const n = ref(8)
const used = computed(()=>{
  const counts = Array(32).fill(0)
  for(let i=0;i<n.value;i++) for(const id of routes[same.value?0:i])counts[id]++
  return counts
})
const here = i => i>=start.value && i<start.value+8
const total = computed(()=>used.value.filter(Boolean).length)
const miss = computed(()=>used.value.filter((v,i)=>v && !here(i)).length)
</script>
<template>
  <figure class="restore-fig">
    <strong>第 2 层 · 每格为一个专家，格内下方是收到的行数</strong>
    <div class="opts">
      <button :aria-pressed="!same" @click="same=false">不同输入</button>
      <button :aria-pressed="same" @click="same=true">重复首行</button>
    </div>
    <div class="opts">
      <button v-for="v in [0,8]" :key="v" :aria-pressed="start===v" @click="start=v">驻留 {{ v }}–{{ v+7 }}</button>
    </div>
    <div class="load">
      <div v-for="(v,i) in used" :key="i" :class="[v?(here(i)?'teal':'gold'):'',{'resident':here(i)}]">
        <small>{{ i }}</small><b>{{ v||'·' }}</b>
      </div>
    </div>
    <label>前 {{ n }} 行，共 {{ n*4 }} 次分派
      <input type="range" min="1" max="8" v-model.number="n" />
    </label>
    <div class="note" aria-live="polite">共用到 {{ total }} 个专家。命中 {{ total-miss }} 个，缺 {{ miss }} 个，至少换入 {{ miss*21 }} MiB。</div>
    <figcaption>带框的八格已驻留。绿色表示命中，橙色表示要换入。滑块改变批内行数，每次从相同的驻留集合开始。</figcaption>
  </figure>
</template>
<style scoped>
.load {display:grid;grid-template-columns:repeat(8,1fr);gap:.23em;margin:.75rem 0}
.load div {text-align:center;border:1px solid transparent;border-radius:.33em}
.load div:not(.teal,.gold) {background:var(--vp-c-bg)}
.load .resident {border-color:var(--sea)}
.load b {display:block;font-size:1.1em}
</style>
