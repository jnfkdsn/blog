<script setup>
import { ref, computed } from 'vue'
const n = ref(10)
const t = ref(1)
const j = computed(() => (t.value+1)%4)
const slot = i => i+8<n.value ? i+9 : 0
</script>

<template>
  <section class="bench device-plot" aria-label="第三组的输入、共享槽与输出">
    <strong>第三组的输入、共享槽与输出</strong>
    <div class="line"><label>长度 {{ n }} <input type="range" v-model.number="n" min="9" max="12"></label></div>
    <small>选择一个消费者，沿它读到的槽向上找写者。</small>
    <div class="cells">
      <span v-for="i in [0,1,2,3]" :key="i" :class="{on:i===j && t+8<n,dim:8+i>=n && !(i===j && t+8<n)}"><small>线程 {{i}}</small>{{i+8<n?'读 '+(i+9):'补 0'}}</span>
    </div>
    <div class="cells">
      <span v-for="i in [0,1,2,3]" :key="i" :class="{on:i===j && t+8<n}"><small>槽 {{i}}</small>{{slot(i)}}</span>
    </div>
    <div class="cells">
      <button v-for="i in [0,1,2,3]" :key="i" :aria-pressed="t===i" @click="t=i"><small>线程 {{i}}</small>{{i+8<n?'写 '+slot((i+1)%4):'不写'}}</button>
    </div>
    <div class="result" aria-live="polite"><template v-if="8+t<n">线程 {{j}} 填槽 {{j}} → 线程 {{t}} 读槽 {{j}} → y[{{8+t}}] = {{slot(j)}}。</template><template v-else>线程 {{t}} 仍然填槽 {{t}}，但没有对应的输出，不消费邻居的值。</template></div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
