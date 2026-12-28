<script setup>
import {ref} from 'vue'
const t=ref(false), k=ref(2)
const params=[[.25,128],[.5,120],[.125,100]]
const col=n=>t.value?Math.floor(n/2):n%3
function transpose(){
  k.value=t.value? k.value%2*3+col(k.value) : col(k.value)*2+Math.floor(k.value/3)
  t.value=!t.value
}
</script>

<template>
  <section class="bench device-plot domain" aria-label="转置前后的按轴量化参数">
    <div class="cap"><strong>存储码都为 128</strong><button :aria-pressed="t" @click="transpose">{{t?'转置回来':'转置矩阵'}}</button></div>
    <small>选择一个位置。转置后仍跟踪同一个元素。</small>
    <div class="cells" :style="{'--n':t?2:3}">
      <button v-for="n in 6" :key="n" :aria-pressed="k===n-1" @click="k=n-1">
        ({{Math.floor((n-1)/(t?2:3))}}, {{(n-1)%(t?2:3)}})
        <b>{{(128-params[col(n-1)][1])*params[col(n-1)][0]}}</b>
      </button>
    </div>
    <small>按第 {{t?0:1}} 轴选取参数</small>
    <div class="cells"><span v-for="([s,z],n) in params" :key="n" :class="{on:n===col(k)}">{{n}} 号<b>{{s}} · {{z}}</b></span></div>
    <div class="result" aria-live="polite">用{{t?'行':'列'}}下标 {{col(k)}}，得到 (128 − {{params[col(k)][1]}}) × {{params[col(k)][0]}} = <b>{{(128-params[col(k)][1])*params[col(k)][0]}}</b>。</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
