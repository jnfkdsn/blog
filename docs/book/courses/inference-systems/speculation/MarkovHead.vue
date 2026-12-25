<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const prev=ref(0)
const enabled=ref(true)
const diff=computed(()=>enabled.value?(prev.value?-1:1)*Math.log(3)/2:0)
const p=computed(()=>1/(1+Math.exp(-2*diff.value)))
</script>

<template>
  <figure class="restore-fig">
    <strong>两列基础分数都是 0</strong>
    <div class="opts">
      <button v-for="i in [0,1]" :key="i" @click="prev=i" :aria-pressed="prev===i">上一项为 {{i}}</button>
      <button :aria-pressed="enabled" @click="enabled=!enabled">加入 Markov 修正</button>
    </div>
    <div class="cells"><span v-for="(z,i) in [diff,-diff]" :key="i" class="blue">词 {{i}} 的偏置<br>{{z.toFixed(3)}}</span></div>
    <div class="prob"><span class="teal" :style="{width:100*p+'%'}">0 · {{(100*p).toFixed()}}%</span><span class="gold" :style="{width:100*(1-p)+'%'}">1 · {{(100*(1-p)).toFixed()}}%</span></div>
    <figcaption>简化的二词模型。基础分数可同时得到，上一项的实际选择决定当前词表分布。</figcaption>
  </figure>
</template>

<style scoped>
.prob{display:flex;overflow:hidden;border-radius:5px;text-align:center;font-size:.8rem}.prob span{padding:.5rem 0}
</style>
