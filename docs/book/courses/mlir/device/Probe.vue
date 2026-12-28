<script setup>
import { ref, computed } from 'vue'
const n=ref(10)
const reveal=ref(false)
const data=computed(()=>Array.from({length:n.value},(_,i)=>i%4===3?i-2:i+1<n.value?i+2:null))
</script>

<template>
  <section class="bench device-plot" aria-label="预测改变补位值后的输出">
    <strong>预测改变补位值后的输出</strong>
    <div class="line"><label>长度 {{n}}<input type="range" min="0" max="12" v-model.number="n" @input="reveal=false"></label></div>
    <small>按公式推算。每行四项，每格上方是原输出。改为 −7 后，哪些格会改变？</small>
    <div class="cells"><span v-for="(a,i) in data" :key="i" :class="{edge:reveal&&a===null}">{{a??0}}<small>{{reveal?(a??'−7'):'?'}}</small></span></div>
    <button type="button" @click="reveal=!reveal" :aria-pressed="reveal">{{reveal?'隐藏对照':'查看对照'}}</button>
    <div class="result" v-if="reveal" aria-live="polite">{{!n?'没有有效输出。':n%4?'只有 y['+(n-1)+'] 改变，它读取末帧的槽 '+(n%4)+'。':'全是完整帧，没有位置改变。'}}</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
