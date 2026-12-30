<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const input=ref(0)
const phase=ref(0)
const c=computed(()=>input.value===1?[[1,0],[0,0]]:input.value===2?[[0,0],[0,0]]:[[1,2],[0,0]])
const rows=computed(()=>phase.value?[[c.value[0][0],0],[c.value[0][1],0]]:c.value)
</script>
<template>
  <figure class="di" data-demo="EmptyRank">
<div class="choose"><button v-for="(s,i) in ['两行跨秩','仅左侧自用','两侧都空']" :key="s" :aria-pressed="input===i" @click="input=i">{{s}}</button></div>
<div class="choose"><button v-for="(s,i) in ['分发','返回']" :key="s" :aria-pressed="phase===i" @click="phase=i">{{s}}</button></div>
<div v-for="(row,i) in rows" :key="i" class="state">秩 {{i}} 发出（含本地）<div class="pair"><div v-for="(v,j) in row" :key="j" :class="{active:v}">到 {{j}} · {{v}} 行</div></div></div>
<div class="readout" aria-live="polite">秩 1 发 {{rows[1][0]}} 行，收 {{rows[0][1]}} 行。{{['本地没有请求，仍需计算两行。','若用全组集合通信，仍要按序调用。','无在途操作时可共同跳过。'][input]}}</div>
<figcaption>只有“两行跨秩”是实际执行记录。其余切换用于推导参与条件。</figcaption>
  </figure>
</template>
