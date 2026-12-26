<script setup>
import {computed,ref} from 'vue'
import './panels.css'
const step=ref(1), len=ref(5)
const tree=computed(()=>{
 const add=(a)=>a.reduce((s,x)=>s+x,0)
 let prev=Array.from({length:8},(_,i)=>i<len.value?i+1:0), out=[]
 for (let d=4;d;d>>=1) {
  const next=prev.slice(0,d).map((x,i)=>x+prev[i+d])
  out.push({d,prev,next,check:add(next)})
  prev=next
 }
 return out
})
const row=computed(()=>tree.value[step.value-1])
</script>
<template>
<figure class="ker exchange">
 <div class="panel">
  <div class="top">追踪最后进入 lane 0 的部分和<span class="label">八个 lane 的缩小示例</span></div>
  <label class="line">输入个数<input type="range" min="0" max="8" v-model.number="len"><b class="num">{{len}}</b></label>
  <div class="options"><button v-for="i in 3" :key="i" @click="step=i" :aria-pressed="step===i">距离 {{8>>i}}</button></div>
  <div class="label">本轮参与最终答案的值</div>
  <div class="slots"><div v-for="i in 8" :key="i"><small>lane {{i-1}}</small><b :class="{dim:i>row.prev.length,source:i>row.d}">{{row.prev[i-1]??'·'}}</b></div></div>
  <svg viewBox="0 0 320 38" width="100%" aria-hidden="true" style="display:block">
   <g v-for="(_,i) in row.next" :key="i" fill="none" stroke-width="1.5">
    <path :d="'M'+(i*40+20)+' 1v35'" stroke="var(--ac)"/>
    <path :d="'M'+((i+row.d)*40+20)+' 1l-'+(row.d*40)+' 34'" stroke="var(--amber)"/>
    <circle :cx="i*40+20" cy="35" r="2" fill="var(--ac)"/>
   </g>
  </svg>
  <div class="slots"><b v-for="i in 8" :key="i" :class="{dim:i>row.next.length}">{{row.next[i-1]??'·'}}</b></div>
  <div aria-live="polite" class="answer">lane 0 取回 lane {{row.d}} 的 {{row.prev[row.d]}}，得到 {{row.prev[0]}} + {{row.prev[row.d]}} = {{row.next[0]}}。{{step===3?'它现在持有全部结果。':'保留的 '+row.d+' 项相加仍为 '+row.check+'。'}}</div>
 </div>
 <figcaption>从 1 开始依次填数，空位填零。斜线表示跨 lane 取值。圆点占位的结果已不在最终答案的依赖路径上，相应线程仍执行交换指令。</figcaption>
</figure>
</template>
<style scoped>
.slots{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));text-align:center}
.slots b,.slots small{display:block}
.slots b{background:var(--tile);color:var(--ac);margin:0 1px;padding:7px 0;border-radius:5px}
.slots b.source{color:var(--amber);background:var(--warm)}
.slots small{color:var(--hint);font-size:11px;line-height:1.25;margin:4px 0}
.slots b.dim{background:var(--vp-c-bg-soft);color:var(--hint)}
</style>
