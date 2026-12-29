<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const x=ref(true)
const pos=ref(33)
const j=computed(()=>Math.floor(pos.value/16))
const pages=computed(()=>[1,2,x.value?3:4])
const page=computed(()=>pages.value[j.value])
const start=computed(()=>x.value?33:32)
function select(isX){x.value=isX;pos.value=Math.min(pos.value,isX?33:34)}
</script>
<template>
  <figure class="ve" aria-label="两条请求的逻辑位置到物理槽号的映射">
    <div class="controls">
      <button v-for="name in ['X','Y']" :key="name" type="button" :aria-pressed="x===(name==='X')" @click="select(name==='X')">请求 {{name}}</button>
      <button type="button" @click="pos=31">共享位置 31</button>
      <button type="button" @click="pos=33">位置 33</button>
    </div>
    <label>位置 {{pos}} · {{pos<start?'读已有历史':'这一轮新增'}}
      <input v-model.number="pos" type="range" min="0" :max="x?33:34" />
    </label>
    <div class="tiles" style="grid-template-columns:repeat(3,1fr)">
      <span v-for="(n,i) in pages" :key="i" :class="{used:i<2,chosen:i===j}">
        <small>逻辑块 {{i}}</small><b>页 {{n}}</b><small>{{i<2?'共享':'私有'}}</small>
      </span>
    </div>
    <div class="box" aria-live="polite">
      <b>块内偏移 {{pos%16}}</b>　<span class="focus">{{page}} × 16 + {{pos%16}} = 槽 {{16*page+pos%16}}</span>
    </div>
    <figcaption>{{pos<32?'两条请求在这个位置读同一个槽。':pos<start?'X 的位置 32 上一轮已经写入，不在本轮写入表里。':'蓝色公式给出的槽号可以在本轮新增 K/V 的写入表里找到。'}} 当前请求本轮写入 {{x?'49':'64、65、66'}}。</figcaption>
  </figure>
</template>
