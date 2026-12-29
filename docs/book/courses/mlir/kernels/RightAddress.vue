<script setup>
import {ref,computed} from 'vue'
const trans=ref(true), k=ref(2)
const b=[1,2,0,-1,3,1,2,4,2,-2,3,1,-1,3,2,0,5,4,-1,2]
const offsets=computed(()=>[0,1,2,3].map(j=>trans.value?j*5+k.value:k.value*4+j))
const data=computed(()=>b.map((_,i)=>b[trans.value?4*(i%5)+Math.floor(i/5):i]))
</script>

<template>
  <section class="bench device-plot domain study" aria-label="同一逻辑行在两种存储次序中的地址">
    <div class="bar"><button v-for="t in [false,true]" :key="String(t)" :aria-pressed="trans===t" @click="trans=t">{{t?'提供 Bᵀ':'提供 B'}}</button></div>
    <div class="line"><label>B 的行号 k = {{k}}<input v-model.number="k" type="range" min="0" max="4"></label></div>
    <small>内存顺序，格内上方为元素偏移，下方为数值</small>
    <div class="cells" :style="{'--n':trans?5:4}"><div v-for="(x,j) in data" :key="j" :class="offsets.includes(j)?'on':'dim'"><small>{{j}}</small>{{x}}</div></div>
    <div class="state" aria-live="polite">偏移 {{offsets.join('，')}}<br>拼成向量 [{{offsets.map(o=>data[o]).join(', ')}}]</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
