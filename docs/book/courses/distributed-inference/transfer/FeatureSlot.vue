<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["到达两段","到达三段","按身份装配","按完成次序"]
const n=computed(()=>Math.min(4,pick.value+2))
const order=['蓝前','红后','蓝后','红前']
const slots=computed(()=>pick.value===3?[0,2,3,1]:[3,1,0,2])
</script>

<template>
  <figure class="di cp ep" data-demo="FeatureSlot">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">特征片段的到达顺序</div>
    <div class="cells" style="--n:4"><div v-for="(s,i) in order" :key="s" :class="{on:i<n}">{{s}}</div></div>
    <div class="cells" style="--n:2">
      <div v-for="(start,j) in [4,30]" :key="start">
        下标 {{start}}–{{start+23}}
        <div v-for="k in slots.slice(2*j,2*j+2)" :key="k" class="state" :class="k>=n?'':pick===3?'mark':'on'">{{k<n?order[k]:'待接收'}}</div>
      </div>
    </div>
    <div class="readout" aria-live="polite">{{['两幅都不完整。','蓝图已完整，红图还缺前半段。','第一张答红，第二张答蓝。','第一张答蓝，第二张答红。'][pick]}}</div>
    <figcaption>每段 12 行。前两步按目标位置展示已到的片段，最后两步比较收齐后的装配方式。</figcaption>
  </figure>
</template>
