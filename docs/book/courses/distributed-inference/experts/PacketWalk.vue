<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["源端打包","分段接收","按专家展开"]
const chunks=computed(()=>[
 [['到 0','A'],['到 1',''],['到 2','AB']],
 [['从 0','AB'],['从 1','CD'],['从 2','']],
 [['专家 4','ABC'],['专家 5','BD']]
][pick.value])
const offset=i=>chunks.value.slice(0,i).reduce((s,x)=>s+x[1].length,0)
</script>

<template>
  <figure class="di cp ep" data-demo="PacketWalk">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div v-for="([label,ids],i) in chunks" :key="i" class="state">
      <div class="tally">{{label}} <small>起点 {{offset(i)}} · 长 {{ids.length}}</small></div>
      <div v-if="ids" class="cells">
        <b v-for="(letter,j) in [...ids]" :key="j" :class="{on:letter==='B'}">{{offset(i)+j}} · {{letter}}</b>
      </div>
    </div>
    <div class="readout" aria-live="polite">{{['B 的发送偏移 2。','B 的接收偏移 1。','B 对应任务 1 和 3，读取同一激活。'][pick]}}</div>
    <figcaption>第一步看秩 0，后两步看秩 2。每个格子的数字都是所在缓冲或任务表的下标。</figcaption>
  </figure>
</template>
