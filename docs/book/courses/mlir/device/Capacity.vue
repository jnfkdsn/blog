<script setup>
import { ref, computed } from 'vue'
const cases=[[128,256,145],[128,128,145],[128,129,145],[129,256,145],[128,256,337]]
const k=ref(0)
const round=x=>Math.ceil(x/16)*16
const d=computed(()=>{
 const [m,n,l]=cases[k.value].map(round)
 const limit=Math.floor(1024/Math.max(m,n))*16
 const bars=[['L1 两对输入',4*(m+n)*l/1024,512],['L0C 累加',m*n/256,128],['L0A 半区 · 满段',m*limit/512,32],['L0B 半区 · 满段',n*limit/512,32]]
 const actual=cases[k.value][2]
 const parts=Array.from({length:Math.ceil(actual/limit)},(_,i)=>Math.min(actual-i*limit,limit))
 return {m,n,l,bars,limit,parts,err:bars.find(([s,a,b])=>a>b)}
})
</script>

<template>
  <section class="bench device-plot" aria-label="V220 模板的分层容量预算">
    <strong>V220 模板的分层容量预算</strong>
    <div class="bar"><button v-for="(c,i) in cases" :key="i" @click="k=i" :aria-pressed="k===i">{{c.join(' × ')}}</button></div>
    <small>按 M、N、K 选择。取整后为 {{d.m}} × {{d.n}} × {{d.l}}。各项使用自己的上限。</small>
    <div v-for="([s,a,b]) in d.bars" :key="s">
      <div>{{s}}　{{a}} / {{b}} KiB {{a>b?'超额':''}}</div>
      <div class="track"><div :class="{bad:a>b}" :style="{width:Math.min(100,100*a/b)+'%'}"></div></div>
    </div>
    <div class="result" aria-live="polite">半区允许 K ≤ {{d.limit}}。<template v-if="d.err">{{d.err[0]}} 已超额，无法按本计划容纳。</template><template v-else>实际分段 {{d.parts.join(' + ')}}，末段按 {{round(d.parts.at(-1))}} 留空间。</template></div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
