<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["一个 E · 先图一","两个 E 并行","一个 E · 先图二"]
const a=computed(()=>pick.value===2?9:7)
const b=computed(()=>pick.value?3:9)
const arrival=computed(()=>[a.value,b.value])
const use=computed(()=>[a.value,Math.max(a.value+3,b.value)])
</script>

<template>
  <figure class="di cp ep" data-demo="EncodeJoin">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">横轴 0–14 ms · 就绪后至 P 消费完</div>
    <template v-for="(t,i) in arrival" :key="i">
      图 {{i+1}} · {{t}} 到达，{{use[i]}} 开始用
      <div class="ruler"><i v-if="use[i]>t" class="alt" :style="{left:t/14*100+'%',width:(use[i]-t)/14*100+'%'}"></i><i :style="{left:use[i]/14*100+'%',width:(i?2:3)/14*100+'%'}"></i></div>
    </template>
    <div class="readout" aria-live="polite">图二提前等 {{use[1]-arrival[1]}} ms，首词在 {{use[1]+2}} ms。</div>
    <figcaption>橙色为等待，随后是预填充。编码设备交出结果后可立即再编码，传输独立进行。</figcaption>
  </figure>
</template>
