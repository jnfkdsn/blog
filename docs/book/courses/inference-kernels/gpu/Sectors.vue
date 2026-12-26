<script setup>
import {ref, computed} from 'vue'
import './panels.css'
const mode=ref(0), offset=ref(0), width=ref(256), k=ref(0)
const variants=[{w:1,g:4},{w:1,g:1},{w:4,g:2},{w:4,g:1}]
const steps=computed(()=>{
  const {w,g}=variants[mode.value], result=[]
  for(let b=0;b<256;b+=w*32*g)
    for(let i=0;i<w;i++)
      for(let j=0;j<g;j++) {
        const cols=Array.from({length:32},(_,l)=>b+(i*32+l)*g+j).filter(c=>c<width.value)
        result.push({warp:i,cols,sectors:[...new Set(cols.map(c=>Math.floor((c+offset.value)/8)))]})
      }
  return result
})
const current=computed(()=>steps.value[k.value])
const all=computed(()=>steps.value.flatMap(x=>x.sectors))
</script>
<template>
<figure class="ker sec">
 <div class="panel">
  <div class="top">同一行的八组标量读取 <span class="label">按列分组列举，不代表执行先后</span></div>
  <div class="options"><button v-for="({g,w},i) in variants" :key="i" :aria-pressed="mode===i" @click="mode=i">{{w}} 束 · 每组 {{g}} 项</button></div>
  <div class="options"><button v-for="n in [256,97]" :key="n" :aria-pressed="width===n" @click="width=n">{{n}} 列</button>
   <button v-for="o in [0,1]" :key="'o'+o" :aria-pressed="o===offset" @click="offset=o">{{o?'错开 4 B':'行首对齐'}}</button>
  </div>
  <div class="options"><span class="label">选一组</span><button v-for="(x,i) in steps" :key="i" :aria-pressed="k===i" @click="k=i">{{i+1}}</button></div>
  <div class="line">warp {{current.warp}} · {{current.cols.length}} 个 lane 读取<span class="num">{{current.cols.length ? '列 '+current.cols.slice(0,4).join('、')+(current.cols.length>4?' … '+current.cols.at(-1):'') : '掩码全假'}}</span></div>
  <div class="map" aria-hidden="true"><span v-for="i in 33" :key="i" :class="{hit:all.includes(i-1),active:current.sectors.includes(i-1)}">{{i-1}}</span></div>
  <div class="metrics" aria-live="polite"><span>本组扇区<b>{{current.sectors.length}}</b></span><span>各组相加<b>{{all.length}}</b></span><span>整行去重<b>{{new Set(all).size}}</b></span></div>
 </div>
 <figcaption>每格为一个 32 字节扇区。深色为本组读取，浅色为其他组涉及的扇区。切换分组时保持相同地址，可以单独看布局的影响。图中允许假设性组合，编译器实际选择见表。</figcaption>
</figure>
</template>
<style scoped>
.map{display:grid;grid-template-columns:repeat(11,1fr);gap:3px}
.map span{line-height:29px;text-align:center;border-radius:4px;font-size:12px;color:var(--hint);background:var(--vp-c-bg-soft)}
.map .hit{background:var(--tile);color:var(--ac)}
.map .active{background:var(--ac);color:var(--vp-c-bg);font-weight:bold}
</style>
