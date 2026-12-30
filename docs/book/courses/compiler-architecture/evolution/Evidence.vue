<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const mode=ref(0)
const rows=[4.633,5.9272,-10.2524,24.71,-.7522,-2.5012,1.4294]
const data=computed(()=>mode.value?[...rows].sort((a,b)=>a-b):rows)
</script>
<template>
 <Diagram title="column 图的七轮成对复测">
  <div class="switches">
   <button v-for="(l,i) in ['按轮次','按差值排序']" :key="l" :aria-pressed="i===mode" @click="mode=i">{{l}}</button>
  </div>
  <div class="sub">← 固定更快　｜　保留更快 →</div>
  <div v-for="(v,i) in data" :key="i" class="pair" :class="{now:mode&&i===3}">
    <div class="plot"><span :style="{left:(50+Math.min(0,v)*2)+'%',width:Math.abs(v)*2+'%',background:v>0?'var(--art-accent)':'var(--vp-c-text-2)'}"></span></div>
    <span>{{v>0?'+':''}}{{v.toFixed(4)}} μs</span>
  </div>
  <div class="note" aria-live="polite">{{mode?'第 4 项是成对差值的中位数。':'留意第 3、4 轮。只报一个平均差值会遮住这次方向变化。'}}</div>
 </Diagram>
</template>
<style scoped>
.pair{display:grid;grid-template-columns:minmax(0,1fr) 7.2rem;align-items:center;text-align:right;gap:3px;padding:4px}
.plot{position:relative;height:1.5rem}
.plot:before{position:absolute;content:'';left:50%;height:100%;border-left:1px solid var(--vp-c-text-2)}
.plot span{position:absolute;top:25%;height:50%;border-radius:2px}
</style>
