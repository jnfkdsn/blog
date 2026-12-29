<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const pos=ref(1)
const run=computed(()=>{
 const a=[3,-16,7,2,null,null,null,null]
 const reads=[]
 for(let i=0;i<4;i++){
   const x=a[i]
   reads.push(x)
   a[pos.value+i]=Math.max(0,x+1+i%2)
 }
 return {reads,y:a.slice(pos.value,pos.value+4),c:a.slice(0,4)}
})
</script>

<template>
  <Panel title="把 Y 的起点移过乘积 C">
    <div class="switches"><button v-for="i in [0,1,2,3,4]" :key="i" @click="pos=i" :aria-pressed="pos===i">+{{4*i}} B</button></div>
    <div class="sub">每格 4 字节，模拟逐项读后写。真实双输出入口拒绝所有重叠。</div>
    <div class="bands"><span v-for="i in 8" :key="i" :class="{mark:i<=4}">{{i<=4?'C':'·'}}</span>
    <span v-for="i in 8" :key="i+8" :class="{mark:i>pos && i<=pos+4,alert:i>pos && i<=4}">{{i>pos && i<=pos+4?'Y':'·'}}</span></div>
    <div class="row"><b>实际读取</b><span>{{run.reads.join('，')}}</span></div>
    <div class="row"><b>写完的 C</b><span>{{run.c.join('，')}}</span></div>
    <div class="row"><b>写完的 Y</b><span>{{run.y.join('，')}}</span></div>
    <div class="note" aria-live="polite">{{pos===0?'Y 算对了，但原来的 C 已被覆盖。':pos===4?'两块相邻且互不覆盖。':'一次写入破坏了后续的读取，Y 也算错了。'}}</div>
  </Panel>
</template>
<style scoped>
.bands{display:grid;grid-template-columns:repeat(8,1fr);text-align:center;gap:4px;margin:16px 0}.bands span{padding:5px 0;border:1px solid var(--art-line);border-radius:5px}
</style>
