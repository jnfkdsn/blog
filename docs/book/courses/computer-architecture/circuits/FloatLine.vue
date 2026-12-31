<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const index=ref(24)
function val(i){const e=i>>3,f=i&7;return e===0?f/32:(1+f/8)*2**(e-3)}
const word=i=>(i>>3).toString(2).padStart(3,'0')+' '+(i&7).toString(2).padStart(3,'0')
const points=computed(()=>Array.from({length:7},(_,i)=>Math.min(49,Math.max(0,index.value-3))+i))
function x(i){
 const pts=points.value
 return 13+278*(val(i)-val(pts[0]))/(val(pts[6])-val(pts[0]))
}
</script>
<template>
<div class="ckt">
 <div class="top">七位格式的非负一侧 <span class="mono">0 {{ word(index) }}</span></div>
 <div class="bar">
  <button :disabled="index===0" @click="--index">前一个</button>
  <input type="range" aria-label="选择非负有限值" min="0" max="55" v-model.number="index">
  <button :disabled="index===55" @click="++index">后一个</button>
 </div>
 <div class="bar">
  <button v-for="i in [0,8,24,48]" :key="i" :aria-pressed="index===i" @click="index=i">{{val(i)}}</button>
  <span class="small">跳到指定值</span>
 </div>
 <svg viewBox="0 0 304 77" role="img" aria-label="局部数轴，七个相邻可表示值">
   <path d="M5 25H299" class="line"/>
   <g v-for="i in points" :key="i" :transform="'translate('+x(i)+' 25)'">
    <path d="M0 -10V10" class="line"/>
    <circle v-if="i===index" r="6" fill="var(--sel)"/>
   </g>
   <text x="5" y="58">{{val(points[0])}}</text>
   <text x="299" y="58" text-anchor="end">{{val(points[6])}}</text>
 </svg>
 <div class="small">数轴按当前七个点缩放。两端标的是窗口边界。</div>
 <div class="answer" aria-live="polite">
  {{index===0?'正零':index<8?'次正规数':'正规数'}}　{{index<8?(index&7)+'/32':'(1 + '+(index&7)+'/8) × 2^('+((index>>3)-3)+')'}} = <b>{{val(index)}}</b>
  <br>向下间距 {{index?val(index)-val(index-1):'—'}}　向上间距 {{index<55?val(index+1)-val(index):'—'}}
 </div>
</div>
</template>
