<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const p=ref(true), q=ref(true), share=ref(true)
const count=computed(()=>Number(p.value)+Number(q.value))
const moved=computed(()=>share.value?Number(count.value>0):count.value)
const work=computed(()=>(p.value?3:10)+(q.value?2:7))
const total=computed(()=>work.value+6*moved.value+2*count.value)
</script>
<template>
  <Diagram title="分别改变 P 和 Q 的位置，观察 H 的上传次数">
    <div class="switches">
      <button :aria-pressed="p" @click="p=!p">P 在 {{p?'GPU':'CPU'}}</button>
      <button :aria-pressed="q" @click="q=!q">Q 在 {{q?'GPU':'CPU'}}</button>
      <button :aria-pressed="share" @click="share=!share">{{share?'允许共用副本':'各自上传'}}</button>
    </div>
    <div class="source">主机 H</div>
    <div class="middle">{{moved?'↓ 上传 '+moved+' 次，花费 '+6*moved:'↓ 原地读取'}}</div>
    <div class="boxes">
      <div v-for="(g,i) in [p,q]" :key="i" :class="['node',{now:g}]">
        {{i?'Q':'P'}} · {{g?'GPU':'CPU'}}<br/>计算 {{i?(g?2:7):(g?3:10)}}
        <span class="sub">{{g?'↓ 回传 2':'已在主机'}}</span>
      </div>
    </div>
    <div class="note" aria-live="polite">计算 {{work}} ＋ 上传 {{6*moved}} ＋ 回传 {{2*count}} ＝ <b>{{total}}</b>。{{total===17?'与全 CPU 持平。':('比全 CPU '+(total>17?'多 ':'少 ')+Math.abs(total-17)+'。')}}</div>
  </Diagram>
</template>
<style scoped>
.source,.middle{text-align:center}
.source{font-weight:600}
.middle{color:var(--vp-c-text-2);border-bottom:1px solid var(--art-line);margin:5px 0;padding-bottom:7px}
</style>
