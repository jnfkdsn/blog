<script setup>
import { computed, ref } from 'vue'
import Diagram from '../planning/Diagram.vue'
const order=ref("BEG"), active=ref(['B','E','G'])
const ms=[2,3,4,5,6,7,8]
const rows = computed(()=>[0,4,8,12].map(d=>ms.map(m=>
  [...order.value].find(v=>active.value.includes(v) && (v==='G' || (v==='B' ? d===0 && m%4===0 : m===8))) || '缺'
)))
const counts=computed(()=>['B','E','G','缺'].map(v=>rows.value.flat().filter(x=>x===v).length))
</script>
<template>
  <Diagram title="每一格只标出最先命中的实现">
    <div class="rail">已装入
      <label v-for="v in ['B','E','G']" :key="v"><input v-model="active" type="checkbox" :value="v" />{{v}}</label>
    </div>
    <div class="switches">
      <button v-for="s in ['BEG','EBG','GBE']" :key="s" :aria-pressed="order===s" @click="order=s">{{s.split('').join(' → ')}}</button>
    </div>
    <div class="sub">横向为批量 M，纵向为地址余数 d</div>
    <div class="cells">
      <span>d</span><span v-for="m in ms" :key="m">{{m}}</span>
      <template v-for="(row,i) in rows" :key="i">
        <span>{{4*i}}</span>
        <b v-for="(tag,j) in row" :key="j" :class="tag==='缺'?'alert':tag==='B'?'mark':tag==='E'?'exact':''">{{tag}}</b>
      </template>
    </div>
    <div class="note" aria-live="polite">B 负责 {{counts[0]}} 格，E 负责 {{counts[1]}} 格，G 负责 {{counts[2]}} 格。{{counts[3]?'还缺 '+counts[3]+' 格，不能满足原承诺。':'服务域内全部覆盖。'}}</div>
  </Diagram>
</template>
<style scoped>
.cells { display:grid; grid-template-columns:1fr repeat(7,minmax(0,1fr)); text-align:center; gap:4px; margin:9px 0 12px; }
.cells b {border-radius:4px; border:1px solid var(--art-line); padding:4px 0; font-size:.86rem;}
.cells .exact {background:var(--art-accent); color:var(--vp-c-bg);}
input {accent-color:var(--art-accent);}
</style>
