<script setup>
import { ref, computed } from 'vue'
const slots = ref(2)
const r=ref(2)
const letters='ABC'
const issued=computed(()=>Math.min(5,r.value+slots.value))
</script>

<template>
  <section class="bench device-plot" aria-label="五行数据的缓冲区轮换与等待">
    <strong>五行数据的缓冲区轮换与等待</strong>
    <div class="bar">缓冲区数 <button v-for="s in [1,2,3]" :key="s" @click="slots=s" :aria-pressed="slots===s">{{s}}</button></div>
    <small>选取即将消费的行，虚框标出它复用的前一行。</small>
    <div class="cells" style="--n:5"><button v-for="k in [0,1,2,3,4]" :key="k" :aria-pressed="r===k" :class="{edge:k===r-slots}" @click="r=k">行 {{k}}<br>{{letters[k%slots]}}</button></div>
    <div class="stack"><div v-for="s in slots" :key="s" :class="{on:r%slots===s-1}">{{letters[s-1]}}　{{[0,1,2,3,4].filter(k=>k%slots===s-1).map(k=>'行 '+k).join(' → ')}}</div></div>
    <div>{{slots*16}} 字节 · 已提交 {{issued}} 组 · 仍可在途 {{issued-r-1}} 组</div>
    <div class="result" aria-live="polite">{{r>=slots?'在发出第 '+r+' 行之前，必须确认第 '+(r-slots)+' 行已经读完。':'这一行首次使用该缓冲区。'}} 要开始消费，还须确认第 {{r}} 行各槽的写入完成。</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
