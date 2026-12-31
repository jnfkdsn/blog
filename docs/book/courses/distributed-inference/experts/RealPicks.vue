<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["连续 · 逐秩","交错 · 逐秩","连续 · 代收","交错 · 代收"]
const stripe=computed(()=>pick.value%2)
const cols=computed(()=>stripe.value?[[8,6,8,8],[8,6,8,8]]:[[7,8,8,6],[8,8,8,7]])
const load=computed(()=>stripe.value?[30,23,28,47]:[31,42,28,27])
</script>

<template>
  <figure class="di cp ep" data-demo="RealPicks">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">目的秩 0、1 在甲，2、3 在乙</div>
    <div class="cells" style="--n:4">
      <div v-for="(n,i) in load" :key="i" :class="{on:i>1}">秩 {{i}}<br>{{n}} 项<div class="bar"><i :style="{width:n/47*100+'%'}"></i></div></div>
    </div>
    <div v-for="(row,a) in cols" :key="a">
      <div class="note">从秩 {{a}} 发起 · 乙上两秩需 {{row[2]}}、{{row[3]}} 行</div>
      <div class="cells" style="--n:2">
        <span>同机 {{row[1-a]}} 行</span>
        <span class="on">跨机 {{pick>=2?8:row[2]+row[3]}} 行</span>
      </div>
    </div>
    <div class="readout" aria-live="polite">跨机 {{pick>=2?16:stripe?32:29}} 行。最忙秩处理 {{Math.max(...load)}} 项。</div>
    <figcaption>上排按部署统计全部任务，条长以两种部署中的最大值 47 为准。下排同机行数不含本地。代收时乙还要转发给内部消费者。</figcaption>
  </figure>
</template>
