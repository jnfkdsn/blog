<script setup>
import {computed, ref} from 'vue'
const p = ref(4)
const trans = ref(false)
const i = computed(()=> Math.floor(p.value/3))
const j = computed(()=> p.value%3)
const at = computed(()=> trans.value ? j.value*2+i.value : p.value)
const v = [4,7,9]
const x = [4,7,9,2,1,8]
const out = computed(()=>trans.value ? [4,2,7,1,9,8] : v.concat(v))
</script>
<template>
  <section class="bench" aria-label="追踪广播和转置的索引映射">
    <div class="bar">
      <button :aria-pressed="!trans" @click="trans=false">广播</button>
      <button :aria-pressed="trans" @click="trans=true">转置</button>
    </div>
    <small>迭代点 (i, j)</small>
    <div class="grid points">
      <button v-for="r in 6" :key="r" :aria-pressed="p===r-1" @click="p=r-1">({{Math.floor((r-1)/3)}},{{(r-1)%3}})</button>
    </div>
    <div class="panes">
      <div>
        <small>{{trans?'输入 X[i,j]':'输入 V[j]'}}</small>
        <div class="grid"><span v-for="(n,k) in (trans?x:v)" :key="k" :class="{hit:k===(trans?p:j)}">{{n}}</span></div>
      </div>
      <div>
        <small>{{trans?'结果 R[j,i]':'结果 R[i,j]'}}</small>
        <div class="grid" :class="{two:trans}"><span v-for="(n,k) in out" :key="k" :class="{hit:k===at}">{{n}}</span></div>
      </div>
    </div>
    <div class="result" aria-live="polite">
      <template v-if="trans">X[{{i}},{{j}}] → R[{{j}},{{i}}] = {{x[p]}}</template>
      <template v-else>V[{{j}}] → R[{{i}},{{j}}] = {{v[j]}}</template>
    </div>
  </section>
</template>
<style scoped>
@import '../rewriting/workbench.css';
.grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;margin:.5rem 0}
.grid.two {grid-template-columns:1fr 1fr}
.points button {justify-content:center;padding:.2rem}
.panes {display:grid;grid-template-columns:1fr 1fr;gap:.7rem}
.grid span {text-align:center;padding:.35rem 0;background:var(--vp-c-bg);border-radius:6px}
.grid .hit {color:var(--tone);font-weight:700;box-shadow:inset 0 0 0 2px var(--tone)}
</style>
