<script setup>
import "./context.css"
import { ref, computed } from "vue"
const amount=ref(0),heads=ref(0)
const t=computed(()=>[1280,6400,12800,25600][amount.value])
const volumes=computed(()=>[.75*2*128000*(heads.value?64:8)*256,.75*t.value*64*256,.75*t.value*64*260].map(x=>x/1048576))
const peak=computed(()=>Math.max(volumes.value[0],volumes.value[1]+volumes.value[2]))
</script>

<template>
  <figure class="di cp" data-demo="MoveQuery">
    <div class="choose"><button v-for="(s,i) in ['新增 1%','新增 5%','新增 10%','新增 20%']" :key="s" :aria-pressed="i===amount" @click="amount=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['8 个 KV 头','64 个 KV 头']" :key="s" :aria-pressed="i===heads" @click="heads=i">{{s}}</button></div>
    <div class="legend">128000 个位置，新查询 {{t}} 行。每秩发送量，MiB</div>
    <div class="tally"><b>Pass-KV</b>{{volumes[0].toFixed(2)}}</div>
    <div class="bar"><i :style="{width:100*volumes[0]/peak+'%'}"></i></div>
    <div class="tally"><b>Pass-Q</b>{{(volumes[1]+volumes[2]).toFixed(2)}}</div>
    <div class="bar"><i :style="{width:100*volumes[1]/peak+'%'}"></i><i class="extra" :style="{width:100*volumes[2]/peak+'%'}"></i></div>
    <div class="keys"><span>去程 {{volumes[1].toFixed(2)}}</span><span>回传 {{volumes[2].toFixed(2)}}</span></div>
    <div class="readout" aria-live="polite">{{volumes[0]<volumes[1]+volumes[2]?'Pass-KV':'Pass-Q'}} 字节较少。</div>
    <figcaption>固定 4 个进程，64 个查询头。图中是公式代入值，未使用论文时延拟合。</figcaption>
  </figure>
</template>
