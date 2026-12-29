<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const index=ref(2)
const picks=['原样读取','写回 A 的副本','换成 B 的前缀']
const wrong=computed(()=>index.value===2)
</script>

<template>
<figure class="ve vc" data-demo="Fault">
<div class="controls"><button v-for="(s,j) in picks" :key="s" @click="index=j" :aria-pressed="index===j">{{s}}</button></div>
<div class="box">
 <strong>新请求命中 A 的 16 项前缀</strong>
 <div class="grid"><div class="lane" :class="wrong?'warn':'safe'">页 1 · 读取位置 0–15<span class="metric">{{wrong?'B 的历史':'A 的历史'}}</span></div>
 <div class="lane">页 3 · 写入位置 16<span class="metric">输入 6602</span></div></div>
 <div class="tags"><span class="chip">命中 16</span><span class="chip">FULL × 1</span><span class="chip">最高分编号 11</span></div>
</div>
<div class="lane bottom" :class="wrong?'warn':'safe'" aria-live="polite">
 相对 A 原解码，改变 {{wrong?151427:0}} 项分数<span class="metric">总变差距离 {{wrong?'0.577275':'0'}}</span></div>
<figcaption>干预只替换第一页内容，地址、页号和待追加的词元均不变。实验使用本地构造的两条提示。</figcaption>
</figure>
</template>
