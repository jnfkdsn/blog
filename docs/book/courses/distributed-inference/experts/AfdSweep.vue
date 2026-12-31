<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["等速","专家加速","带宽下降","临界对照","出口拥塞","增加偏斜"]
const data=computed(()=>[
 [1,.5,1,2702,3440,2],[.5,.5,1,2702,2372,4],[.5,2,1,2702,2538,4],
 [.5,2.25,1,2702,2832,4],[.5,3,1,2702,3714,4],[.5,.5,1.5,3278,2404,3]
][pick.value])
</script>

<template>
  <figure class="di cp ep" data-demo="AfdSweep">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="legend">g = {{data[0]}} · q = {{data[1]}} · s = {{data[2]}}</div>
    <div v-for="i in [3,4]" :key="i" class="state">
      <div class="tally"><b>{{i===3?'合并 EP':'分离 AFD'}}</b><span>{{data[i]}} 拍</span></div>
      <div class="bar"><i :class="{extra:data[i]>3000}" :style="{width:data[i]/40+'%'}"></i></div>
      {{i===3?'四卡轮用 · 2':'两侧各两卡 · '+data[5]}} 个微批
    </div>
    <div class="readout" aria-live="polite">{{data[3]<data[4]?'合并':'分离'}}先完成，两者相差 {{Math.abs(data[3]-data[4])}} 拍。<template v-if="pick===3">若只给合并侧等间隔排法，分离反而快 138 拍。</template></div>
    <figcaption>满条为 4000 拍，超过 3000 拍的方案另标颜色。每次都从相同设备数、相同 96 行出发，按本节列出的排法重新取最短时间。</figcaption>
  </figure>
</template>
