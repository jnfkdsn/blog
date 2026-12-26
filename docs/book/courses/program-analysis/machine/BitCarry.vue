<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const samples=[['00?1','0011'],['0??1','00?1'],['?001','?111'],['1111','0001']]
const n=ref(0)
const show=(s:number[])=>s.length===1?String(s[0]):'?'
const opts=(s:string)=>s==='?'?[0,1]:[Number(s)]
const uniq=(s:number[])=>[...new Set(s)].sort()
const rows=computed(()=>{
  let c=[0]
  const r=[]
  for(let k=0;k<4;k++) {
    const [x,y]=samples[n.value].map(s=>s[3-k])
    const t=uniq(opts(x).flatMap(i=>opts(y).flatMap(j=>c.map(h=>i+j+h))))
    const out=uniq(t.map(v=>Math.floor(v/2)))
    r.push({k,x,y,c:show(c),t:t.join('、'),s:show(uniq(t.map(v=>v%2))),out:show(out)})
    c=out
  }
  return r
})
</script>
<template>
  <StudyFigure label="逐位加法与可能的进位">
    <div class="controls"><button v-for="(p,i) in samples" :key="i" :aria-pressed="i===n" @click="n=i">{{p.join(' + ')}}</button></div>
    <div class="sheet">
      <div class="bits line"><span>位</span><span>输入</span><span>进位入</span><span>总数</span><span>和位</span><span>进位出</span></div>
      <div v-for="r in rows" :key="r.k" class="bits"><span>{{r.k}}</span><span>{{r.x}}+{{r.y}}</span><span>{{r.c}}</span><span>{{r.t}}</span><b class="value">{{r.s}}</b><span>{{r.out}}</span></div>
    </div>
    <div class="hint" aria-live="polite">从位 0 向下算，问号允许 0 或 1。把和位从下往上读得到 <b class="value mono">{{rows.map(r=>r.s).reverse().join('')}}</b>。最高位的进位不写入四位结果。</div>
  </StudyFigure>
</template>
<style scoped>
.bits{display:grid;grid-template-columns:.52fr 1fr 1.17fr 1.38fr .86fr 1.17fr;align-items:center;gap:2px;font-size:clamp(12px,3vw,15px);text-align:center;padding:7px 0}
.line{color:var(--muted);border-bottom:1px solid var(--line)}
</style>
