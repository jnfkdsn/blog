<script setup>
import { ref,computed } from 'vue'
import '../gpu/panels.css'
import {rows,pair,join} from './affine'
const cut=ref(3), reset=ref(true)
const values=computed(()=>{
 let local=[1,0],h=2
 return rows.map(([a,b],i)=>{
  const first=i===0||i===cut.value
  if(first&&(i===0||reset.value))h=i===0?2:5
  h=a*h+b
  const f=first&&(i===0||reset.value)?[0,h]:[a,b]
  local=join(i%4?local:[1,0],f)
  return {i,h,first,f:pair(f),prefix:pair(local),uses:local[0]!==0}
 })
})
</script>
<template>
<figure class="ker segmented">
<div class="panel">
 <div class="top">甲的初态 2，乙的初态 5<span class="label">两块各四行</span></div>
 <div class="options"><button v-for="n in [3,4,5]" :key="n" @click="cut=n" :aria-pressed="cut===n">乙从行 {{n}} 开始</button></div>
 <div class="options"><button :aria-pressed="reset" @click="reset=true">使用乙的初态</button><button :aria-pressed="!reset" @click="reset=false">误接甲的末态</button></div>
 <div class="entry"><b>行</b><b>编码后</b><b>块内前缀</b><b>输出</b></div>
 <div class="entry" v-for="r of values" :key="r.i" :class="{boundary:r.i===4,start:r.first,wrong:r.i>=cut&&!reset}"><span>{{r.i<cut?'甲':'乙'}} {{r.i}}</span><span>{{r.f}}</span><span>{{r.prefix}}</span><b>{{r.h}}</b></div>
 <div class="answer" aria-live="polite">乙的首行应得到 {{rows[cut][0]*5+rows[cut][1]}}，当前得到 {{values[cut].h}}。第二块有 {{values.slice(4).filter(r=>r.uses).length}} 行用到前块末态。</div>
</div>
<figcaption>横线标出固定的块边界。块内前缀从每块开头重新合并，输出一列则代入了实际的入口状态。</figcaption>
</figure>
</template>
<style scoped>
.entry{display:grid;grid-template-columns:1fr 1.5fr 1.65fr .85fr;text-align:center;font-size:13px;padding:4px 0}
.entry.start{background:var(--tile);color:var(--ac)}.entry.boundary{border-top:2px solid var(--hint)}
.entry.wrong{background:var(--warm);color:var(--amber)}
</style>
