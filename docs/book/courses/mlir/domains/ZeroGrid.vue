<script setup>
import {ref,computed} from 'vue'
const q=ref(131), z=ref(128)
const lo=computed(()=>Math.max(0, Math.min(249, q.value-3)))
</script>

<template>
  <section class="bench device-plot domain" aria-label="在同一个八位码表上移动实数原点">
    <strong>一个存储码代表什么数</strong>
    <div class="bar">零点<button v-for="v in [128,120,0]" :key="v" :aria-pressed="z===v" @click="z=v">{{v}}</button></div>
    <div class="line"><label>码 {{q}}<input v-model.number="q" aria-label="无符号存储码" type="range" min="0" max="255"></label></div>
    <div class="bar"><button @click="q=0">清零字节</button><button @click="q=z">填实数零</button><button @click="q=131">写入 131</button></div>
    <small>附近七个格点，上方为码，下方为表达值</small>
    <div class="cells" style="--n:7"><span v-for="d in 7" :key="d" :class="{on:q===lo+d-1}">{{lo+d-1}}<b>{{(lo+d-1-z)/4}}</b></span></div>
    <div class="result" aria-live="polite">0.25 × ({{q}} − {{z}}) = <b>{{(q-z)/4}}</b>。当前范围为 [{{-z/4}}, {{(255-z)/4}}]。</div>
  </section>
</template>

<style scoped>
@import './domains.css';
.domain .cells span {padding:.36rem 0}
.domain .cells b {font-size:clamp(.62rem,2.7vw,.83rem);letter-spacing:-.04em;font-weight:550}
@media(max-width:430px){.domain .cells{display:flex;flex-wrap:wrap}.domain .cells span{flex:1 1 21%}}
</style>
