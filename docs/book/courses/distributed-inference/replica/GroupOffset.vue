<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const start=ref(192), u=ref(64)
const g=computed(()=>Math.floor((start.value+u.value)/128))
const guessed=computed(()=>Math.floor(start.value/128)+Math.floor(u.value/128))
</script>
<template>
  <figure class="di" data-demo="GroupOffset">
<div class="choose"><button v-for="a in [0,192,384]" :key="a" :aria-pressed="start===a" @click="start=a">起点 {{a}}</button></div>
<label>局部行 {{u}}　全局行 {{start+u}}<input type="range" v-model.number="u" min="0" max="191"></label>
<div class="choose"><button v-for="v in [63,64,127,128]" :key="v" :aria-pressed="v===u" @click="u=v">{{v}}</button></div>
<div class="pair"><div class="active">先还原全局行<br>组 {{g}}</div><div :class="{bad:g!==guessed}">两项分别整除<br>组 {{guessed}}</div></div>
<div class="readout" aria-live="polite">{{g===guessed?'这个坐标取到相同的参数组。':'遗漏进位，取成了前一组的尺度和零点。'}} 实际组范围为全局行 {{128*g}} 至 {{128*g+127}}。</div>
<figcaption>只演示元数据索引。每片固定取 192 行，原文件每组 128 行。</figcaption>
  </figure>
</template>
