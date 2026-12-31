<script setup>
import "./context.css"
import { ref, computed } from "vue"
const i=ref(0)
const places=computed(()=>i.value===1?[0,1]:[1,1])
</script>

<template>
  <figure class="di cp" data-demo="HeadSwap">
    <div class="choose"><button v-for="(s,j) in ['分发前','按头收齐','按行送回']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="legend">只追踪打包第 6 行，即 A 的位置 9</div>
    <div class="pair"><div v-for="r in [0,1]" :key="r"><b>秩 {{r}}</b>
    <div v-for="g in [0,1]" :key="g" class="state" :class="places[g]===r?'active':''">
    {{places[g]===r?(i===2?'输出头 ':'查询头 ')+(2*g)+'、'+(2*g+1):'—'}}
    <div v-if="places[g]===r&&i===1">读取 KV 头 {{g}}</div></div></div></div>
    <div class="readout" aria-live="polite">{{['这一行由秩 1 发起，头 0、1 即将跨秩。','每个进程持有一个 KV 头的全部位置。','秩 1 持有第 6 行的全部头。'][i]}}</div>
    <figcaption>空格只表示这一组头的这行不在此处。两个进程同时处理其他行。</figcaption>
  </figure>
</template>
