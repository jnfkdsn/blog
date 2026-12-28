<script setup>
import {computed,ref} from 'vue'
const n=ref(11), test=ref(false)
const take=computed(()=>n.value>=8 && !test.value ? n.value-n.value%8 : 0)

</script>

<template>
  <section class="bench" aria-label="自动向量化后按长度和地址差选择的路径">
    <div class="bar"><label>长度 N = {{n}} <input type="range" v-model.number="n" min="0" max="24"></label></div>
    <div class="bar">
      <button :aria-pressed="!test" @click="test=false">Y 在 X 之后 128 字节</button>
      <button :aria-pressed="test" @click="test=true">改为相差 4 字节</button>
    </div>
    <div v-if="n" class="matrix" style="--n:8">
      <span v-for="i in n" :key="i" :class="i>take?'alt':'hit'" :style="i%4===0&&i<take?{borderRightWidth:'4px'}:{}">{{i-1}}</span>
    </div>
    <div class="result" aria-live="polite">
      <div>{{!n?'直接返回':n<8?'长度小于 8，进入标量路径':test?'地址差小于 32，进入标量路径':'两项检查都通过，进入向量路径'}}。</div>
      <div v-if="n">向量 {{take/8}} 轮 × 8 项，标量 {{n-take}} 项。</div>
    </div>
    <small>实线每四格一组，虚线为标量。第二个选项仅用来读分支。N 大于 1 时两区重叠，超出实验允许的调用范围。</small>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
