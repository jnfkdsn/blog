<script setup>
import {computed, ref} from 'vue'
const j = ref(16)
const r = ref(3)
const tiled = ref(true)
const visits = computed(() => {
  const steps = []
  for(let q=0;q<2;++q) {
    if(tiled.value) {
      for(let h=0;h<7;++h)
        for(let u=0;u<16 && 16*q+u<17;++u) steps.push({col:q*16+u,term:h})
    } else {
      for(let u=0;u<16 && 16*q+u<17;++u)
        for(let h=0;h<7;++h) steps.push({col:q*16+u,term:h})
    }
  }
  return steps
})
const position = computed(()=>visits.value.findIndex(x=>x.col===j.value && x.term===r.value))
function move(by) {
  const next=visits.value[position.value+by]
  if(next) {j.value=next.col; r.value=next.term}
}
const term = h => (h-6) * ((17*h+j.value)%13-6)
const before = computed(()=>Array.from({length:r.value},(_,h)=>term(h)).reduce((s,v)=>s+v,0))
const factor = computed(()=> (17*r.value+j.value)%13-6)
const number = n => n<0 ? '(' + n + ')' : String(n)
</script>
<template>
  <figure class="binding">
    <div class="tabs" role="group" aria-label="切换循环次序，保持计算坐标">
      <button type="button" :aria-pressed="!tiled" @click="tiled=false">逐列完成</button>
      <button type="button" :aria-pressed="tiled" @click="tiled=true">组内交错</button>
    </div>
    <label>列 j = {{j}} <input type="range" v-model.number="j" min="0" max="16"></label>
    <label>项 r = {{r}} <input type="range" v-model.number="r" min="0" max="6"></label>
    <div class="data" aria-live="polite">
      <small>外层循环 · 第 0 行的第 {{position+1}} 次有效更新</small>
      <div v-if="tiled">i=0　q={{Math.floor(j/16)}}　r={{r}}　u={{j%16}}</div>
      <div v-else>i=0　j={{j}}　r={{r}}</div>
      <div class="bind">↓　vj = {{tiled ? '16 × '+Math.floor(j/16)+' + '+(j%16)+' = ' : ''}}{{j}}</div>
      <small>块内坐标　(vi, vj, vr) = (0, {{j}}, {{r}})</small>
      <div>A[0,{{r}}] × W[{{r}},{{j}}] = {{r-6}} × {{number(factor)}}</div>
      <strong>X[0,{{j}}]　{{before}} + {{number(term(r))}} = {{before+term(r)}}</strong>
    </div>
    <div class="tabs">
      <button type="button" :disabled="position===0" @click="move(-1)">上一次更新</button>
      <button type="button" :disabled="position===118" @click="move(1)">下一次更新</button>
    </div>
    <figcaption>切换次序看同一项。前后移动时，只计有效更新，跳过初始化和偏置。</figcaption>
  </figure>
</template>
<style scoped>
.binding{--ink:#086759;--fill:#d8f3ed;background:var(--vp-c-bg-soft);padding:16px;border-radius:13px;margin:24px 0;font-variant-numeric:tabular-nums;font-size:14px;line-height:1.8}
:global(.dark .binding){--ink:#90edd7;--fill:#103f38}
.tabs,label{display:flex;align-items:center;gap:10px;margin-bottom:10px}
button{border:1px solid var(--vp-c-divider);background:var(--vp-c-bg);border-radius:8px;min-height:37px;padding:4px 14px}
button[aria-pressed=true]{color:var(--ink);font-weight:600;border-color:currentColor;background:var(--fill)}
button:disabled{opacity:.55;cursor:default}
button:focus-visible{outline:2px solid var(--ink)}
label{display:grid;grid-template-columns:72px 1fr}
input{accent-color:var(--ink);width:100%;cursor:pointer}
.data{background:var(--vp-c-bg);border-radius:8px;padding:12px 14px;margin-bottom:12px}
.bind,strong{color:var(--ink);font-weight:650}
.bind{margin:6px 0;border-bottom:1px solid var(--vp-c-divider);padding:0 0 8px}
small,figcaption{color:var(--vp-c-text-2);font-size:13px}
@media(max-width:500px){.binding{padding:10px;font-size:13px}.data{padding:10px}button{padding:5px 9px}}
</style>
