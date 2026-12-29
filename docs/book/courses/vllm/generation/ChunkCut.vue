<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const limit=ref(5)
const chunks=computed(()=>{
 const out=[]
 let r=null
 ;[3,1,7,2].forEach((n,i)=>{
  if(!r||r.used+n>limit.value){r={used:0,items:[]};out.push(r)}
  r.items.push({name:'ABCD'[i],n});r.used+=n
 })
 return out
})
</script>

<template>
<figure class="ve vc gen" data-demo="ChunkCut">
<div class="controls"><button v-for="n in [4,5,8,9,13]" :key="n" :aria-pressed="limit===n" @click="limit=n">上限 {{n}}</button></div>
<div aria-live="polite">
<div class="flow"><div v-for="(g,i) in chunks" :key="i" :class="['lane',g.used>limit?'warn':'safe']">
<b>第 {{i+1}} 块 · {{g.used}} 行</b> {{g.used>limit?'单条超过上限':''}}
<div class="trace"><span class="slot" v-for="x in g.items" :key="x.name" :style="{flexGrow:x.n}">{{x.name}} × {{x.n}}</span></div>
</div></div>
<div class="box">共 {{chunks.length}} 块，最大一块 {{Math.max(...chunks.map(g=>g.used))}} 行</div>
</div>
<figcaption>整条请求进入同一次验证。调高上限，观察 C 何时能与 D 同块。</figcaption>
</figure>
</template>
