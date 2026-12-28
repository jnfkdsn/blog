<script setup>
import {computed,ref} from 'vue'
const exp=ref(24),shift=ref(13)
const f=Math.fround
const x=computed(()=>2**exp.value)
const delta=computed(()=>2**(-shift.value))
const show=n=>n===0?'0':n.toExponential(6)

</script>

<template>
  <section class="bench" aria-label="按单精度舍入的两个数值实验">
    <div class="bar"><label>首项 = 2 的 {{exp}} 次方 <input type="range" min="22" max="26" v-model.number="exp"></label></div>
    <div class="result" aria-live="polite">
      <div>首项 {{x}} 加 1，舍入到 {{f(x+1)}}。</div>
      <div>从左向右得到 {{f(f(f(x+1)-x)+3)}}，正负首项先抵消得到 {{f(f(x-x)+f(1+3))}}。</div>
    </div>
    <div class="bar"><label>偏移量 δ = 2 的 −{{shift}} 次方 <input type="range" min="10" max="16" v-model.number="shift"></label></div>
    <div class="result" aria-live="polite">
      <div>(1 + δ) × (1 − δ) − 1</div>
      <div>先舍入乘积，再减 1 得 {{show(f(f((1+delta)*(1-delta))-1))}}。</div>
      <div>只在末尾舍入得 {{show(f(-delta*delta))}}。</div>
    </div>
    <small>每次规定的舍入用 Math.fround 完成。这里只用二进制可精确表示的输入，第二题的精确结果直接用 −δ² 计算。</small>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
