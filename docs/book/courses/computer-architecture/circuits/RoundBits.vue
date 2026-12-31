<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const base=ref(8), g=ref(true), r=ref(false), s=ref(false)
const inc=computed(()=>g.value && (r.value||s.value||!!(base.value&1)))
const mark=computed(()=>4*Number(g.value)+2*Number(r.value)+Number(s.value))
const label=x=>x===16?'1.000 × 2¹':'1.'+(x-8).toString(2).padStart(3,'0')
</script>
<template>
<div class="ckt">
 <div class="top">保留四位有效数字 <button @click="base=8;g=true;r=s=false">恢复中点</button></div>
 <div class="bar"><label>保留部分 {{label(base)}}<input type="range" min="8" max="15" v-model.number="base"/></label></div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <span class="tile">L = {{base&1}}</span>
  <button :aria-pressed="g" @click="g=!g">G = {{Number(g)}}</button>
  <button :aria-pressed="r" @click="r=!r">R = {{Number(r)}}</button>
  <button :aria-pressed="s" @click="s=!s">S = {{Number(s)}}</button>
 </div>
 <svg viewBox="0 0 304 68" role="img" aria-label="精确值在相邻可表示值之间的位置">
   <path d="M12 19H292M12 10V28M152 10V28M292 10V28" class="line"/>
   <circle :cx="12+35*mark" cy="19" r="6" fill="var(--sel)"/>
   <text x="4" y="53">{{base/8}}</text>
   <text x="152" y="53" text-anchor="middle">{{(base+.5)/8}}</text>
   <text x="300" y="53" text-anchor="end">{{(base+1)/8}}</text>
 </svg>
 <div class="small">点 G、R、S 改动尾部。为画出一个具体的数，S 为 1 时只点亮 R 后第一位。</div>
 <div class="answer" aria-live="polite">{{mark===4?'恰在中点，选末位为 0 的候选。':mark>4?'已超过中点。':'未到中点。'}}<br>
 {{(base+mark/8)/8}} 舍入为 {{label(base+Number(inc))}}，即 {{(base+Number(inc))/8}}。</div>
</div>
</template>
