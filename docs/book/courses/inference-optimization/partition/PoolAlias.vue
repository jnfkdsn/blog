<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const i=ref(0),j=ref(0)
const p=computed(()=>i.value?0:2)
const offset=computed(()=>32768*p.value+1024*15+16384*j.value)
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">A 在位置 15 写下的第一个分量</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['原页表','页号轮换']" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div><div class="controls"><button type="button" v-for="(label,idx) in ['K','V']" :key="label" :aria-pressed="j===idx" @click="j=idx">{{ label }}</button></div>
    <div class="pair wide">
<div>写入 pool<br><b>[{{p}}, {{j}}, 15, 0, 0]</b></div>
<div>读取 table<br><b>[{{p}}, 15, {{j}}, 0, 0]</b></div></div>
<div class="result" aria-live="polite">两条路径的元素偏移都是 {{offset}}。相对本次页池基址偏移 {{2*offset}} 字节。</div>
  </div>
  <figcaption>轮换后，新物理页承载相同的逻辑位置。只改读者或只改写者都会破坏这个对应。</figcaption>
</figure>
</template>
