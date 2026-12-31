<script setup>
import {ref,computed} from 'vue'
import samples from '../../../../../examples/computer-architecture/processor/results/multiply.json'
import './circuit.css'
const pos=ref(6)
const r=computed(()=>samples[pos.value-1])
const state=['IDLE','RUN','HOLD']
const event=s=>s.in_valid&&s.in_ready?'接收输入':s.out_valid&&s.out_ready?'交付结果':s.out_valid?'等待下游':s.state===1?'迭代':'空闲'
const signals=[['输入有效','in_valid'],['允许接收','in_ready'],['结果有效','out_valid'],['下游就绪','out_ready']]
function path(key){
 return samples.map((d,i)=>(i?' H '+(66+i*16)+' V ':'M 66 ')+(d[key]?0:14)).join('')+' H306'
}
</script>
<template>
<div class="ckt">
 <div class="top">沿前采样 · 第 {{pos}} 拍 <span class="small">高为 1，低为 0</span></div>
 <svg viewBox="0 0 312 147" role="img" aria-label="两笔乘法在十五个采样沿上的四根握手信号">
  <rect :x="66+16*(pos-1)" y="1" width="16" height="145" fill="var(--tint)" stroke="var(--sel)"/>
  <g v-for="i in 15" :key="i" :transform="'translate('+(58+i*16)+' 0)'">
   <path d="M-8 22V143" stroke="var(--wire)" stroke-dasharray="2 3"/>
   <text text-anchor="middle" y="15" style="font-size:11px">{{i}}</text>
  </g>
  <g v-for="([label,key],i) in signals" :key="key" :transform="'translate(0 '+(26+32*i)+')'">
   <text x="0" y="12" style="font-size:13px">{{label}}</text>
   <path :class="i%2?'on':'line'" :d="path(key)"/>
   <circle :cx="58+16*pos" :cy="r[key]?0:14" r="3" fill="var(--sel)"/>
  </g>
  <rect v-for="i in 15" :key="'t'+i" :x="66+16*(i-1)" y="0" width="16" height="146" fill="transparent" style="cursor:pointer" @click="pos=i"/>
 </svg>
 <div class="bar" style="justify-content:space-between;gap:5px">
   <button :disabled="pos===1" @click="pos--">上一拍</button>
   <input type="range" min="1" max="15" v-model.number="pos" aria-label="选择采样沿" style="width:34%">
   <button :disabled="pos===15" @click="pos++">下一拍</button>
 </div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <span v-for="key in ['p','u','v','left']" class="tile" :key="key"><span class="small">{{key}}</span>{{r[key]}}</span>
 </div>
 <div class="answer" aria-live="polite"><b>{{state[r.state]}} · {{event(r)}}</b><br>
   输入 {{r.in_valid?r.a+' × '+r.b:'无请求'}}，结果线 {{r.result}}（{{r.out_valid?'有效':'无效'}}）<br>
   <span v-if="r.state===1">沿后 P = {{r.p}} + {{r.v%2?r.u:0}} = {{r.p+(r.v%2?r.u:0)}}</span>
   <span v-else-if="r.out_valid">{{r.out_ready?'本沿交付，沿后回到空闲。':'下游未接收，积和有效位保持。'}}</span>
   <span v-else>{{r.in_valid?'沿后装入这对操作数。':'两笔工作都已结束。'}}</span>
 </div>
</div>
</template>
