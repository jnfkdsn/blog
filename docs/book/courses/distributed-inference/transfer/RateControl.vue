<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["原始到达率","都增加 8%","只把 M 加到 30","只把 M 加到 35"]
const t=computed(()=>pick.value===1?108:100)
const m=computed(()=>[25,27,30,35][pick.value])
const rows=computed(()=>[['E',2*m.value,60],['P',256*t.value+512*m.value,46080],['出口',8*t.value+20*m.value,1400],['D',8*t.value+32*m.value,1800]])
</script>

<template>
  <figure class="di cp ep" data-demo="RateControl">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">每秒 T {{t}} 条，M {{m}} 条 · 需求 / 容量</div>
    <template v-for="[label,n,cap] in rows" :key="label">
      <span :class="{hot:n>=cap}">{{label}}　{{n}} / {{cap}}　{{(n/cap*100).toFixed(1)}}%</span>
      <div class="bar"><i :style="{width:Math.min(n/cap,1)/1.2*100+'%'}"></i><i v-if="n>cap" class="extra" :style="{width:(n/cap-1)/1.2*100+'%'}"></i></div>
    </template>
    <div class="readout" aria-live="polite">{{['出口需求 1300 MiB/s，负载率最高。','出口超出 4 MiB/s。','编码与出口同时达到上限。','编码缺 10 幅/s，出口和 D 也超载。'][pick]}}</div>
    <figcaption>各行单位依次为图像、提示行、MiB 和解码位置每秒。满条为容量的 120%。</figcaption>
  </figure>
</template>
