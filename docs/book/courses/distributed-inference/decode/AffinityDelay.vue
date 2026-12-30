<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const q=ref(5), remote=ref(false)
const cost=computed(()=>[q.value+4,remote.value?10:16])
</script>
<template>
  <figure class="di" data-demo="AffinityDelay">
<div class="choose"><button v-for="(n,i) in ['另一侧重算','另一侧可拉取']" :key="n" :aria-pressed="remote===!!i" @click="remote=!!i">{{n}}</button></div>
<label>命中侧多等 {{q}} ms<input type="range" v-model.number="q" min="0" max="20" aria-label="命中侧多等的毫秒数"></label>
<div class="legend">副本 0 · 本地命中　{{cost[0]}} ms</div>
<div class="track"><span v-if="q" class="other" :style="{width:q/24*100+'%'}"></span><span style="width:16.666%">4</span></div>
<div class="legend">副本 1 · {{remote?'传输后补算':'全部重算'}}　{{cost[1]}} ms</div>
<div class="track"><span v-if="remote" class="other" style="width:25%">6</span><span :style="{width:(remote?4:16)/24*100+'%'}">{{remote?4:16}}</span></div>
<div class="readout" aria-live="polite">{{cost[0]===cost[1]?'两边同时完成':'副本 '+(cost[0]<cost[1]?0:1)+' 早 '+Math.abs(cost[1]-cost[0])+' ms 完成'}}。</div>
<figcaption>假设排队或拉取在计算前完成。暖色为等待或传输，另一段是剩余计算。此处只比较首词时间。</figcaption>
  </figure>
</template>
