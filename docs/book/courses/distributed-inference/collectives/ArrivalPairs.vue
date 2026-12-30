<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const alt=ref(false)
const pairs=computed(()=>alt.value?[[1,9],[9,1]]:[[1,1],[9,9]])
</script>
<template>
  <figure class="di" data-demo="ArrivalPairs">
<div class="choose"><button :aria-pressed="!alt" @click="alt=false">一起变慢</button><button :aria-pressed="alt" @click="alt=true">交替变慢</button></div>
<div class="keys"><span>到达前</span><span>等同伴</span></div>
<div class="pair"><div v-for="(row,i) in pairs" :key="i">
<b>第 {{i+1}} 轮 · {{Math.max(...row)}} ms</b>
<div v-for="(v,j) in row" :key="j">秩 {{j}} · {{v}} + {{Math.max(...row)-v}}
<div class="bar"><i :style="{width:v*100/9+'%'}"></i><i class="extra" :style="{width:(Math.max(...row)-v)*100/9+'%'}"></i></div>
</div></div></div>
<div class="readout" aria-live="polite">组平均 {{alt?9:5}} ms。每轮两秩合计平均等待 {{alt?8:0}} ms。</div>
<figcaption>从同一轮的共同起点量到各秩到达。横轴固定为 9 ms，两个秩各自的平均到达时刻始终为 5 ms。</figcaption>
  </figure>
</template>
