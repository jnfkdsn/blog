<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const share=ref(true)
const term=ref(0)
const values=[5,7,13,15]
const xs=ref([5,5,5])
function switchMode(shared:boolean) {
  share.value=shared
  xs.value=shared ? [5,5,5] : [5,7,5]
  term.value=0
}
function set(x:number){
  if(share.value)xs.value=[x,x,x]
  else xs.value[term.value]=x
}
const sum=computed(()=>xs.value.reduce((n,x,i)=>n+(x<<i),0))
const binary=(n:number)=>(n%16).toString(2).padStart(4,'0')
const same=computed(()=>xs.value.every(x=>x===xs.value[0]))
</script>
<template>
  <StudyFigure label="三个部分积是否共享同一个 x">
    <div class="controls">
      <button :aria-pressed="share" @click="switchMode(true)">共享 x</button>
      <button :aria-pressed="!share" @click="switchMode(false)">分别选择 x</button>
    </div>
    <div>固定 y = 7。每项的 x 都符合 <span class="mono">?1?1</span>。</div>
    <div v-if="!share" class="controls">
      <button v-for="k in [0,1,2]" :key="k" :aria-pressed="term===k" @click="term=k">第 {{ k+1 }} 项</button>
    </div>
    <div class="controls">
      <button v-for="x in values" :key="x" :aria-pressed="xs[term]===x" @click="set(x)">{{ x }}</button>
    </div>
    <div class="sheet sums mono">
      <template v-for="(x,k) in xs" :key="k">
        <b :class="{value:share||term===k}">{{ x }} × {{ 1<<k }}</b>
        <span>{{ x<<k }}</span>
        <span>{{ binary(x<<k) }}</span>
      </template>
      <strong>总和</strong><strong>{{ sum }}</strong>
      <strong>{{ binary(sum).slice(0,1) }}<mark>{{ binary(sum)[1] }}</mark>{{ binary(sum).slice(2) }}</strong>
    </div>
    <div class="hint">右栏只留四位，标记的是第 2 位（最低位编号为 0）。</div>
    <div aria-live="polite" class="value">{{ same?'三项来自同一个 x。':'三项选了不同的 x。' }}
      {{ (sum&4)?'第 2 位为 1，真实乘法不可能产生它。':'第 2 位为 0。' }}</div>
  </StudyFigure>
</template>
<style scoped>
.sums{display:grid;grid-template-columns:1fr 1fr 1fr;text-align:right;gap:6px 0}
.sums :nth-child(3n+1){text-align:left}
.sums strong{border-top:1px solid var(--line);padding-top:7px}
mark{color:var(--accent);background:var(--wash);text-decoration:underline}
</style>
