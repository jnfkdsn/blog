<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const token=ref(0), h=ref(16), lane=ref(2)
const w=computed(()=>24*token.value+h.value)
const partner=computed(()=>lane.value^16)
const offset=computed(()=>token.value*4096+h.value*128+4*lane.value)
</script>

<template>
<figure class="ve vc" data-demo="WarpPair">
<div class="controls"><button v-for="t in [0,32,63]" :key="t" :aria-pressed="token===t" @click="token=t">行 {{t}}</button></div>
<div class="controls"><button v-for="j in [0,15,16,23]" :key="j" :aria-pressed="h===j" @click="h=j">{{j<16?'Q '+j:'K '+(j-16)}}</button></div>
<div class="box">
 <div>全局 warp {{w}}　·　块 {{Math.floor(w/8)}} 内第 {{w%8}} 个 warp</div>
 <div class="threads">
  <button v-for="j in 32" :key="j" :aria-label="'线程 '+(j-1)" :aria-pressed="lane===j-1" :class="{mate:partner===j-1}" @click="lane=j-1">{{j-1}}</button>
 </div>
 <div class="grid" aria-live="polite"><div class="lane">lane {{lane}} · 坐标 {{4*lane}}–{{4*lane+3}}<br/>起始偏移 {{offset}}</div>
 <div class="lane safe">lane {{partner}} · 配对坐标 {{4*partner}}–{{4*partner+3}}<br/>起始偏移 {{offset+(partner-lane)*4}}</div></div>
</div>
<figcaption>选择一个线程查看交换对象。偏移按联合张量的元素计算。行 63 属于 64 行规格中的填充部分。</figcaption>
</figure>
</template>

<style scoped>
.ve.vc .threads {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 4px;
  margin: 10px 0;
}
.ve.vc .threads button {
  border-radius: 6px;
  min-height: 35px;
  padding: 4px 0;
  font-size: 13px;
}
.ve.vc .threads [aria-pressed="true"] {background:var(--blue); color:var(--paper)}
.ve.vc .threads .mate {background:var(--teal); color:var(--paper)}
@media(max-width: 480px) {
  .ve.vc .threads {grid-template-columns:repeat(4,minmax(0,1fr))}
}
</style>
