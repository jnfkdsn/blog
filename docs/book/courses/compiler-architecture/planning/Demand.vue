<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const roots = ref('R')
const nodes = ['R','T','P','Q','H']
const sources = { R:'PQ', T:'HH', P:'H', Q:'H', H:'' }
const uses = computed(()=>{
  const list = Object.fromEntries(nodes.map(v=>[v,[]]))
  Array.from(roots.value).forEach((v,i)=>list[v].push('返回 '+(i+1)))
  for(const op of nodes)
    if(list[op].length) Array.from(sources[op]).forEach((v,i)=>list[v].push(op+' 输入 '+(i+1)))
  return list
})
</script>

<template>
  <Panel title="每个被激活的操作向谁取数">
    <div class="switches">
      <button v-for="r in ['PQ','R','RH','RT','P','PP']" :key="r" :aria-pressed="roots===r" @click="roots=r">交付 {{r.split('').join('、')}}</button>
    </div>
    <div class="center mono">H → (P, Q) → R　　(H, H) → T</div>
    <div v-for="op in nodes" :key="op" class="row">
      <b>{{op}} · {{uses[op].length}}</b>
      <span :class="{'mark':op==='H'}">{{uses[op].join('，') || '无需求'}}</span>
    </div>
    <div class="note" aria-live="polite">H 有 {{uses.H.length}} 个有效使用位置。{{roots==='PP'?'两个出口复用同一个 P。':roots==='RT'?'T 的两个位置都要计入。':'未使用的操作不向上游取数。'}}</div>
  </Panel>
</template>
