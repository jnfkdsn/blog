<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const q=ref(-4),s=ref(.5)
const correct=computed(()=>8+s.value*q.value), late=computed(()=>s.value*(4+q.value))
</script>
<template>
<figure class="ker scale">
 <div class="panel">
  <div class="top">两组码值内积的相消<span class="label">第一组固定 4 × 2 = 8</span></div>
  <label class="line">第二组内积<input type="range" v-model.number="q" min="-8" max="8"><b>{{ q }}</b></label>
  <div class="options">第二组尺度积<button v-for="c of [.5,1,2]" :key="c" @click="s=c" :aria-pressed="s===c">{{ c }}</button></div>
  <div class="line">逐组缩放<b>8 + ({{ q }}) × {{ s }} = {{ correct }}</b></div>
  <div class="axis"><i :style="{left:(50+Math.min(0,correct)*2)+'%',width:Math.abs(correct)*2+'%'}"></i></div>
  <div class="line">统一缩放<b>(4 + {{ q<0?'('+q+')':q }}) × {{ s }} = {{ late }}</b></div>
  <div class="axis"><i :style="{left:(50+Math.min(0,late)*2)+'%',width:Math.abs(late)*2+'%',background:'var(--amber)'}"></i></div>
  <div class="answer" aria-live="polite">两种结果相差 {{ Math.abs(correct-late) }}。{{ s===2?'两组可以共用尺度积。':q===-4?'码值相消后，丢失的贡献不能靠末尾缩放补回。':'此处只在最后乘了第二组的尺度积。' }}</div>
 </div>
 <figcaption>中线为零，两个算式都使用精确数值，单独考察改变运算次序的后果。</figcaption>
</figure>
</template>
<style scoped>
.axis{height:16px;position:relative;background:var(--vp-c-bg-soft)}
.axis:after{content:'';position:absolute;left:50%;top:-2px;bottom:-2px;border-left:1px solid var(--text)}
.axis i{display:block;position:absolute;top:2px;bottom:2px;background:var(--ac)}
</style>
