<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["目标页 0","目标页 1","目标页 2","尾页 4"]
const start=computed(()=>[0,6,12,24][pick.value])
const end=computed(()=>Math.min(start.value+6,27))
const pieces=computed(()=>Array.from({length:4},(_,i)=>[Math.max(i*8,start.value),Math.min((i+1)*8,end.value),i]).filter(([a,b])=>a<b))
</script>

<template>
  <figure class="di cp ep" data-demo="CrossShards">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">源页长 8 · 仅画 27 个有效位置</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)">
      <span v-for="i in 27" :key="i" :class="{'blue':i-1>=start&&i<=end}">{{i-1}}</span>
    </div>
    <div class="note">组装目标页 · 页内按位置递增</div>
    <div class="segments">
      <span v-for="[a,b,i] in pieces" :key="i" :style="{flex:b-a}">源 {{i}}<br>{{a}}–{{b-1}}</span>
      <span v-if="pick===3" style="flex:3" class="gap">空</span>
    </div>
    <div class="readout" aria-live="polite">{{['一片 6 行','切为 2 行和 4 行','切为 4 行和 2 行','有效 3 行'][pick]}}。当前层段和头段合计 {{(end-start)*7*2*2*512}} 字节。</div>
    <figcaption>固定第 0–6 层和头 0、1。上方每排是一张源页，下方每段按行数取宽度。</figcaption>
  </figure>
</template>
