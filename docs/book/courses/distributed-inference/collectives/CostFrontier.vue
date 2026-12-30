<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const rows=ref(1), bw=ref(20)
const m=computed(()=>4096*rows.value)
const times=computed(()=>[12+1.5*m.value/(1000*bw.value),8+4*m.value/(1000*bw.value)])
</script>
<template>
  <figure class="di" data-demo="CostFrontier">
<div class="choose"><button v-for="v in [1,7,8,27]" :key="v" :aria-pressed="rows===v" @click="rows=v">{{v}} 行</button></div>
<div class="choose"><button v-for="b in [10,20,80]" :key="b" :aria-pressed="bw===b" @click="bw=b">{{b}} GB/s</button></div>
<div class="keys"><span>逐轮启动</span><span>传输</span></div>
<div v-for="(t,i) in times" :key="i">{{i?'整块树 · 4 轮':'环 · 6 轮'}}　{{t.toFixed(3)}} μs
<div class="bar"><i :style="{width:100*(i?8:12)/Math.max(...times)+'%'}"></i><i class="extra" :style="{width:100*(t-(i?8:12))/Math.max(...times)+'%'}"></i></div>
</div>
<div class="readout" aria-live="polite">{{m}} 字节，分界 {{1600*bw}} 字节。{{times[0]<times[1]?'环较快':'整块树较快'}}。</div>
<figcaption>四秩全双工模型。每轮启动 2 μs，两条柱共用时间尺度。试着只改变带宽，观察分界往哪个方向移动。</figcaption>
  </figure>
</template>
