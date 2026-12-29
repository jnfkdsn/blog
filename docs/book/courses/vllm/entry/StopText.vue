<script setup>
import { ref } from 'vue'
import './entry.css'
const stage = ref(0)
const options = ['收到 Friday','再到逗号','假设到句点并结束']
</script>

<template>
  <figure class="ve" aria-label="停止串 day, 与跨词元的字符暂留">
    <div class="controls">
      <button type="button" v-for="(word,i) in options" :key="word" :aria-pressed="stage===i" @click="stage=i">{{ word }}</button>
    </div>
    <div class="letters">
      <span v-for="(c,i) in '␣Friday'+['',',','.'][stage]" :key="i" :class="i<4||stage===2?'tint':stage===1?'cut':'hold'">{{ c }}</span>
    </div>
    <div class="dim">␣ 表示一个空格。词元 6602 覆盖前七格。</div>
    <div class="pair" aria-live="polite">
      <div class="box">本次交付<div class="mono label">{{ JSON.stringify([' Fri','','day.'][stage]) }}</div></div>
      <div class="box">累计可见<div class="mono label">{{ JSON.stringify(stage===2?' Friday.':' Fri') }}</div></div>
    </div>
    <figcaption>{{ ['蓝色部分可以先发出。后缀 day 仍可能成为停止串的一部分。','匹配 day,。删去四个字符后，留下的内容已经发过。','假设末项为句点且已达上限。没有匹配，连同此前暂留的 day 一起发出。'][stage] }}</figcaption>
  </figure>
</template>

<style scoped>
.letters { display:flex; gap:3px; margin:6px 0; }
.letters span { flex:0 0 calc((100% - 21px) / 8); padding:8px 0; font:600 18px var(--vp-font-family-mono); border-radius:5px; text-align:center; }
.letters span:nth-child(8) { border-left:2px solid var(--ink); }
.hold { color:var(--warm); border:1px dashed currentColor; }
.cut { color:var(--warm); text-decoration:line-through 2px; background:var(--panel); }
.pair { margin-top:12px; }
</style>
