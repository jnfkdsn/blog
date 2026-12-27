<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const t=ref(33)
const end=computed(()=>[32*Math.floor(t.value/32),Math.max(0,t.value-32)])
const active=computed(()=>end.value[0]+end.value[1])
const used=computed(()=>active.value*48+(2*t.value-active.value)*256)
const pool=computed(()=>16384+(end.value[0]/16+Math.ceil(end.value[1]/16))*772)
</script>
<template>
<figure class="ker pr-seal">
 <div class="panel">
  <div class="top">同一位置的键和值，何时离开 FP16 区<span class="label">每一小段 16 行</span></div>
  <label class="line">长度 {{t}}<input type="range" min="1" max="96" v-model.number="t"></label>
  <div class="options"><button v-for="j in [31,32,33,63,64,65,96]" :key="j" @click="t=j" :aria-pressed="t===j">{{j}}</button></div>
  <div v-for="(n,i) in end" :key="i">
   <div class="line"><b>{{i?'值 V':'键 K'}}</b><span>{{n}} 行两位码，{{t-n}} 行 FP16</span></div>
   <div class="pages"><div v-for="p in 6" :key="p"><i v-for="r in 16" :key="r" :class="(p-1)*16+r<=n?'low':(p-1)*16+r<=t?'raw':''"/></div></div>
  </div>
  <div class="metrics"><span>有效字节<b>{{used}}</b></span><span>按页预留字节<b>{{pool}}</b></span></div>
  <div class="answer" aria-live="polite">本轮{{t%32===0?"封存一整块键":"将键暂存"}}，{{t>32?"压缩位置 "+(t-33)+" 的值":"值仍全为 FP16"}}。{{end[0]>end[1]?"有 "+(end[0]-end[1])+" 个位置的键已压缩，值还在残留区。":""}}</div>
 </div>
 <figcaption>左端从位置 0 开始，主题色为压缩行，暖色为原值。下方按本章容量实验的两份固定残留区和 16 行页估算预留空间。</figcaption>
</figure>
</template>
<style scoped>
.pages{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:4px}.pages div{display:grid;grid-template-columns:repeat(16,1fr);border-radius:4px;overflow:hidden;background:var(--vp-c-bg-soft)}.pages i{height:27px}.pages .low{background:var(--ac)}.pages .raw{background:var(--amber)}
</style>
