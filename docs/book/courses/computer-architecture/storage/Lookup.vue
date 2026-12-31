<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
const offset=ref(4),valid=ref(true),old=ref(128)
const addr=computed(()=>8192+offset.value)
const group=computed(()=>Math.floor(addr.value/16)%4)
const tag=computed(()=>Math.floor(addr.value/64))
const hex=v=>'0x'+v.toString(16)
const bin=(x,n)=>x.toString(2).padStart(n,'0')
</script>
<template>
<figure class="ckt map">
  <div class="top">地址 {{hex(addr)}}<small>缓存预置，查找不改内容</small></div>
  <div class="bar"><label>相对偏移 {{offset}} B<input v-model.number="offset" type="range" min="0" max="124" step="4"></label></div>
  <div class="grid">
    <span>标签 26 位</span><span>组 2 位</span><span>偏移 4 位</span>
    <span class="tile">…{{bin(tag,8)}}</span><span class="tile hot">{{bin(group,2)}}</span><span class="tile">{{bin(offset%16,4)}}</span>
    <b>{{tag}}</b><b>{{group}}</b><b>{{offset%16}}</b>
  </div>
  <div class="bar"><label><input v-model="valid" type="checkbox">全部有效</label>
    <button v-for="t in [128,129]" :key="t" @click="old=t" :aria-pressed="t===old">预置标签 {{t}}</button>
  </div>
  <div class="slots"><span v-for="i in 4" :key="i" class="tile" :class="{hot:i-1===group}">组 {{i-1}}<br>{{valid?hex(old*64+16*(i-1)):'空'}}</span></div>
  <div class="answer" aria-live="polite">第 {{group}} 组{{!valid?'无有效副本，未命中。': old!==tag?'标签不符，未命中。':'命中。从行内偏移 '+(offset%16)+' 取四个字节。'}}</div>
</figure>
</template>
<style scoped>
.map .grid{grid-template-columns:1.5fr 1fr 1fr;font-size:12px;margin-bottom:15px}
.slots{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;text-align:center;font-size:12px}
</style>
