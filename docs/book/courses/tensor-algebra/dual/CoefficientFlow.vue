<script setup>
import { computed, ref } from 'vue'
import '../unit.css'
const weights=ref([4,5,6])
const f=[2,0,2]
const back=computed(()=>[0,1,2].map(i=>weights.value.reduce((a,c,e)=>a+(f[e]===i?c:0),0)))
const addends=i=>weights.value.flatMap((v,e)=>f[e]===i?[v<0?'('+v+')':v]:[]).join(' + ')
</script>

<template>
  <figure class="ta-figure">
    <figcaption>每一列只收集标有 1 的那些行</figcaption>
    <div class="ta-bar">
      <button @click="weights=[4,5,6]">原系数</button>
      <button @click="weights=[1,0,-1]">首尾之差</button>
      <button @click="weights=[10,5,0]">只用前两格</button>
    </div>
    <div class="flow">
      <small>输出系数</small><small v-for="i in 3" :key="i">输入 {{ i-1 }}</small>
      <template v-for="(i,j) in f" :key="j">
        <label>{{ j }}<input v-model.number="weights[j]" :aria-label="'读数 '+j+' 的系数'" type="range" min="-10" max="10"><b>{{ weights[j] }}</b></label>
        <span class="ta-cell" v-for="c in 3" :key="c" :class="i===c-1?'ta-hit':''">{{ +(i===c-1) }}</span>
      </template>
      <small>取到的项</small><small v-for="i in 3" :key="i">{{ addends(i-1)||'空和' }}</small>
      <b>输入系数</b><b v-for="(v,i) in back" :key="i" class="ta-cell ta-alt">{{ v }}</b>
    </div>
    <div class="ta-note" aria-live="polite">
      {{ back.every(v=>v===0)?'所有输入都得到零。': '代入 x = (5, −1, 7)，两条计算路径都得到 '+(5*back[0]+7*back[2])+'。' }}
    </div>
  </figure>
</template>
<style scoped>
.flow {display:grid;grid-template-columns:2.3fr repeat(3,1fr);gap:7px;align-items:center;text-align:center}
label {display:grid;grid-template-columns:1em minmax(0,1fr) 1.7em;gap:2px;align-items:center;min-height:38px}
input {width:100%;min-width:0;accent-color:var(--ta-accent)}
</style>
