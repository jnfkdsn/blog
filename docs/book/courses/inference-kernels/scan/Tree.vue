<script setup>
import {computed, ref} from 'vue'
import '../gpu/panels.css'
import {rows,segment,pair} from './affine'
const row=ref(6)
const path=computed(()=>{
 let l=0,r=8,parts=[]
 while(r-l>1){
   const m=(l+r)/2, right=row.value>=m
   const arrow=right?'右转，追加 ['+l+', '+m+')':'左转，继承'
   if(right) l=m
   else r=m
   parts.push({right,arrow,l,r,entry:pair(segment(0,l))})
 }
 return parts
})
</script>
<template>
<figure class="ker tree">
<div class="panel">
 <div class="top">上扫保存的区间变换<span class="label">单请求，不编码初态</span></div>
 <div v-for="n of [1,2,4]" :key="n" class="layer">
  <span v-for="(_,i) of n" :key="i" :class="{take:path.some(p=>p.right&&p.l===8*(i+1)/n && p.r-p.l===8/n)}">{{pair(segment(i*8/n,(i+1)*8/n))}}</span>
 </div>
 <div class="options"><button v-for="(f,i) of rows" :key="i" :aria-pressed="i===row" @click="row=i">行 {{i}}　{{pair(f)}}</button></div>
 <b>下扫至第 {{row}} 行，根的入口是 (1, 0)</b>
 <div class="line" v-for="p of path" :key="p.r-p.l"><span>{{p.arrow}}</span><span>进入 [{{p.l}}, {{p.r}})　{{p.entry}}</span></div>
 <div class="answer" aria-live="polite">本行之前 {{pair(segment(0,row))}}　→　包含本行 {{pair(segment(0,row+1))}}</div>
</div>
<figcaption>选一行，沿树从上到下读三次转向。上方标出的左子树是整段加入前缀的区间。若最后追加的是单个叶子，可在行按钮读出它的变换。</figcaption>
</figure>
</template>
<style scoped>
.layer{display:flex;gap:4px;margin:5px 0}
.layer span{flex:1;text-align:center;background:var(--vp-c-bg-soft);border-radius:5px;font-size:13px;padding:4px 0}
.layer span.take{color:var(--ac);background:var(--tile);font-weight:600}
.line{font-size:13px}
</style>
