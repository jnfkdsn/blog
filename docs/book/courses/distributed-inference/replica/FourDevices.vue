<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const mode=ref(1), copies=ref(false), scratch=ref(false), share=ref(false)
const items=[[40000],[1009,32,32],[1009,33,31],[1025,32,32]]
const layout=computed(()=>items[mode.value])
const rows=computed(()=>[2,4].map(p=>{
 const limit=(p===2?4096:12288)-(scratch.value?256:0)
 const pages=limit/(p===2||copies.value?2:1)
 const nums=p===4?[mode.value?64:1]:mode.value?layout.value.slice(1):[1,0]
 const counts=nums.map(n=>n*Math.ceil(layout.value[0]/16)-(share.value?Math.max(n-1,0)*8:0))
 return {p,pages,counts,ok:Math.max(...counts)<=pages}
}))
</script>
<template>
  <figure class="di" data-demo="FourDevices">
<div class="choose"><button v-for="(t,i) in ['一条 40000','1009 · 各 32 条','1009 · 33 和 31 条','1025 · 各 32 条']" :key="i" :aria-pressed="mode===i" @click="mode=i">{{t}}</button></div>
<div class="choose">
 <button @click="share=!share" :aria-pressed="share">组内共享 8 页</button>
 <button @click="scratch=!scratch" :aria-pressed="scratch">每组秩 0 多用 256 MiB</button>
 <button @click="copies=!copies" :aria-pressed="copies">TP4 的 KV 存两份</button>
</div>
<div class="pair" aria-live="polite">
 <div v-for="r in rows" :key="r.p" :class="r.ok?'active':'bad'">
  <b>TP{{r.p}}　{{r.ok?'能放下':'放不下'}}</b><br>每副本 {{r.pages}} 页
  <div v-for="(n,i) in r.counts" :key="i">第 {{i+1}} 组需 {{n}} 页
   <div class="bar"><i :class="{extra:n>r.pages}" :style="{width:Math.min(100,n/r.pages*100)+'%'}"></i></div>
   {{n>r.pages?'缺 '+(n-r.pages)+' 页':'余 '+(r.pages-n)+' 页'}}
  </div>
 </div>
</div>
<figcaption>独立假设算例。共享仅发生在同一副本内，TP4 一组接收所有请求。卡片只判断给定时刻的容量。</figcaption>
  </figure>
</template>
