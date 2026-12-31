<script setup>
import "./context.css"
import { ref, computed } from "vue"
const which=ref(1)
const w=computed(()=>[1,4,10][which.value])
const n=computed(()=>Math.min(8,w.value-1))
const edge=computed(()=>Array.from({length:8},(_,j)=>Math.min(8,Math.max(0,w.value-1-j))))
</script>

<template>
  <figure class="di cp" data-demo="WindowHalo">
    <div class="choose"><button v-for="(s,i) in ['宽 1','宽 4','宽 10']" :key="s" :aria-pressed="i===which" @click="which=i">{{s}}</button></div>
    <div class="legend">左段要提供的旧位置，橙色表示至少被用一次</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)"><span v-for="i in 8" :key="i" :class="i>8-n?'orange':'mute'">{{i-1}}</span></div>
    <div class="legend">右段各行需要的旧位置数</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)"><span v-for="(v,j) in edge" :key="j" :class="{blue:v}">q{{8+j}}<b>{{v}}</b></span></div>
    <div class="readout" aria-live="polite">合起来借 {{n}} 个位置，逐行单独借则共 {{edge.reduce((a,b)=>a+b)}} 次。</div>
    <figcaption>窗口包括当前位置。图中只统计跨段读取，不计右段自己的键值。</figcaption>
  </figure>
</template>
