<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["1 GB/s","10 GB/s","50 GB/s"]
const rate=computed(()=>[1,10,50][pick.value])
const budget=computed(()=>4596480/1e6/rate.value)
</script>

<template>
  <figure class="di cp ep" data-demo="QuantLink">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">同一条链路 · 只计有效字节</div>
    <template v-for="[name,n] in [['FP32',6193152],['INT8 含比例',1596672]]" :key="name">
      {{name}} · {{(n/1e6/rate).toFixed(5)}} ms
      <div class="bar"><i :style="{width:n/6193152*100+'%'}"></i></div>
    </template>
    <div class="state">若编解码合计 0.3 ms<br><b>{{budget>.3?'缩短':'增加'}} {{Math.abs(budget-.3).toFixed(4)}} ms</b></div>
    <div class="readout" aria-live="polite">时间预算 {{budget.toFixed(5)}} ms。</div>
    <figcaption>GB 取十进制。条长按同一速率下的相对时间绘制。速率与 0.3 ms 均为假设。</figcaption>
  </figure>
</template>
