<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const early = ref(true)
const separate = ref(false)
const wrong = computed(()=>early.value&&!separate.value)
const old = [1,3,5,9], q = [3,0,7,5]
const data = computed(()=> wrong.value?q:old)
const p = computed(()=>[0,2].flatMap(i=>[data.value[i]+3*data.value[i+1],2*data.value[i]+data.value[i+1]]))
</script>

<template>
  <Panel title="在逐点分支写回之后，乘法会读到什么">
    <div class="switches">
      <button :aria-pressed="early" @click="early=true">先算 Q</button>
      <button :aria-pressed="!early" @click="early=false">先算 P</button>
      <button :aria-pressed="!separate" @click="separate=!separate">{{separate?'Q 另存':'Q 覆盖 H'}}</button>
    </div>
    <div class="boxes">
      <div v-for="(mat,k) in [data,p,q,p.map((v,i)=>v+q[i])]" :key="k" class="node" :class="{alert:wrong&&k!==2}">
        {{['乘法读到','P','Q','R'][k]}}
        <div class="boxes mono"><b v-for="(x,i) in mat" :key="i">{{x}}</b></div>
      </div>
    </div>
    <div class="note" aria-live="polite">{{wrong?'乘法开始时原来的 H 已经丢失，Q 本身仍然正确。':separate?'H 单独保留，两个顺序都正确。':'P 已经读完，才能把 Q 写回 H。'}}</div>
  </Panel>
</template>
