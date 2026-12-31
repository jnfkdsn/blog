<script setup>
import "./context.css"
import { ref, computed } from "vue"
const amount=ref(0),heads=ref(0)
const t=computed(()=>[1280,6400,12800,25600][amount.value])
const variants = [[64, 8], [64, 64], [128, 8]]
const volumes = computed(() => {
  const [q, kv] = variants[heads.value]
  return [2 * 128000 * kv * 256, t.value * q * 256, t.value * q * 260]
    .map(bytes => 0.75 * bytes / 1048576)
})
const peak=computed(()=>Math.max(volumes.value[0],volumes.value[1]+volumes.value[2]))
</script>

<template>
  <figure class="di cp" data-demo="MoveQuery">
    <div class="choose"><button v-for="(s,i) in ['新增 1%','新增 5%','新增 10%','新增 20%']" :key="s" :aria-pressed="i===amount" @click="amount=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['64 Q / 8 KV','64 Q / 64 KV','128 Q / 8 KV']" :key="s" :aria-pressed="i===heads" @click="heads=i">{{s}}</button></div>
    <div class="legend">128000 个位置，新查询 {{t}} 行。每个参与者的发送量，MiB</div>
    <div class="tally"><b>Pass-KV</b>{{volumes[0].toFixed(2)}}</div>
    <div class="bar"><i :style="{width:100*volumes[0]/peak+'%'}"></i></div>
    <div class="tally"><b>Pass-Q</b>{{(volumes[1]+volumes[2]).toFixed(2)}}</div>
    <div class="bar"><i :style="{width:100*volumes[1]/peak+'%'}"></i><i class="extra" :style="{width:100*volumes[2]/peak+'%'}"></i></div>
    <div class="keys"><span>去程 {{volumes[1].toFixed(2)}}</span><span>回传 {{volumes[2].toFixed(2)}}</span></div>
    <div class="readout" aria-live="polite">{{volumes[0]<volumes[1]+volumes[2]?'Pass-KV':'Pass-Q'}} 字节较少。计入回传的交点为 {{ (100*variants[heads][1]/variants[heads][0]*512/516).toFixed(2) }}%。</div>
    <figcaption>固定四方轮转。两组数分别是查询头数和 KV 头数。按整节点的头数代入时，读到的是节点合计。图中是公式代入值，未使用论文时延拟合。</figcaption>
  </figure>
</template>
