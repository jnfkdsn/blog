<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const s=ref(5), kind=ref(0)
const stage=computed(()=>kind.value?s.value%2:Math.floor(s.value/4))
const tp=computed(()=>kind.value?s.value>>2:s.value%2)
const peer=computed(()=>[s.value^(kind.value?4:1),s.value^(kind.value?1:4),s.value^2])
</script>
<template>
  <figure class="di" data-demo="MeshGroups">
<div class="choose"><button v-for="(n,i) in ['按流水级放置','按张量分片放置']" :key="n" :aria-pressed="kind===i" @click="kind=i">{{n}}</button></div>
<div v-for="host in [0,1]" :key="host">
<div class="legend">{{host?'右机':'左机'}} · 选择全局秩</div>
<div class="choose"><button v-for="n in [0,1,2,3]" :key="n" :aria-pressed="s===4*host+n" @click="s=4*host+n">秩 {{4*host+n}}</button></div></div>
<div class="state">副本 {{(s>>1)%2}} · 第 {{stage}} 级 · 张量分片 {{tp}}</div>
<div class="readout" aria-live="polite">秩 {{s}} 的 TP 同伴为 {{peer[0]}}，PP 同伴为 {{peer[1]}}，另一副本的对应秩为 {{peer[2]}}。</div>
<figcaption>选择同一进程，再改变放置。坐标和同伴由全局秩的三个二进制位还原。</figcaption>
  </figure>
</template>
