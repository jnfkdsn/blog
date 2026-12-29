<script setup>
import {ref,computed} from 'vue'
const a=ref(7), b=ref(-1)
const bits=n=>(n&15).toString(2).padStart(4,'0')
const diff=computed(()=>((a.value-b.value+8)&15)-8)
const same=computed(()=>(a.value<0)===(b.value<0))
</script>

<template>
  <section class="bench device-plot domain study" aria-label="用符号位和位向量减法实现有符号比较">
    <div class="bar"><b>四位有符号比较</b>
     <button v-for="[u,v] in [[7,-1],[-8,1],[-2,-8]]" :key="u" :aria-pressed="a===u&&b===v" @click="a=u;b=v">{{u}} 与 {{v}}</button>
    </div>
    <div class="line"><label>a = {{a}}<input type="range" min="-8" max="7" v-model.number="a"></label></div>
    <div class="line"><label>b = {{b}}<input type="range" min="-8" max="7" v-model.number="b"></label></div>
    <div class="cells">
     <span v-for="([k,n],i) in [['a',a],['b',b],['差的低四位',diff]]" :key="k" :class="{on:i===(same?2:0)}">
      <small>{{k}}</small><span class="mono"><strong>{{bits(n)[0]}}</strong>{{bits(n).slice(1)}}</span>
     </span>
    </div>
    <small>粗体为符号位。高亮格给出实际采用的判断。</small>
    <div class="result" aria-live="polite">
      数学差为 {{a-b}}，低四位按有符号读为 {{diff}}。
      {{same?'同号，看差。':'异号，看 a。'}}
      <b>a &lt; b 为{{(same?diff:a)<0?'真':'假'}}。</b>
      {{(diff<0)!==(a<b)?'只检查差的符号会判反。':''}}
    </div>
  </section>
</template>

<style scoped>
@import './study.css';
.mono strong {color:var(--vp-c-warning-1);font-weight:800}
</style>
