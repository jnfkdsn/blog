<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const a=ref(7),b=ref(15)
const s=x=>x>=8?x-16:x
const bits=x=>x.toString(2).padStart(4,'0')
const y=computed(()=>(a.value-b.value)&15)
const n=computed(()=>y.value>>3)
const c3=computed(()=>((a.value&7)+(7-(b.value&7))+1)>>3)
const c4=computed(()=>(a.value+15-b.value+1)>>4)
const v=computed(()=>c3.value^c4.value)
</script>
<template>
<div class="ckt">
 <div class="top">四位减法器 <button @click="a=8;b=1">试 −8 减 1</button></div>
 <div class="bar"><label>A<input type="range" v-model.number="a" min="0" max="15"><b class="mono">{{bits(a)}}</b></label></div>
 <div class="bar"><label>B<input type="range" v-model.number="b" min="0" max="15"><b class="mono">{{bits(b)}}</b></label></div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
 <span>c₃</span><span>c₄</span><span>N</span><span>V</span>
 <div v-for="(val,i) in [c3,c4,n,v]" :key="i" class="tile" :class="{hot:val}">{{val}}</div>
 </div>
 <div class="answer" aria-live="polite">差的低四位 {{bits(y)}}，补码值 {{s(y)}}<br>
 数学整数的差 {{s(a)-s(b)}}，{{v?'越界，需翻转 N':'在范围内，保留 N'}}。</div>
 <div class="two" style="margin-top:8px">
 <div>有符号　N ⊕ V = {{n^v}}<br>{{s(a)}} {{s(a)<s(b)?'小于':'不小于'}} {{s(b)}}</div>
 <div>无符号　¬c₄ = {{1-c4}}<br>{{a}} {{a<b?'小于':'不小于'}} {{b}}</div>
 </div>
</div>
</template>
