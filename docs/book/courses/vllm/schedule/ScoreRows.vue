<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const start=ref(63)
const skip=ref(false)
const hit=computed(()=>skip.value?0:Math.floor(start.value/16)*16)
const pad=computed(()=>start.value-hit.value)
</script>
<template>
  <figure class="ve" aria-label="129 项提示的计分起点、可复用整页和要重算的行">
    <div class="controls">
      <button type="button" :aria-pressed="!skip" @click="skip=false">显式允许读</button>
      <button type="button" :aria-pressed="skip" @click="skip=true">默认跳过读</button>
    </div>
    <label>首个预测行 {{start}}，首个目标位置 {{start+1}}
      <input v-model.number="start" type="range" min="0" max="127"/>
    </label>
    <div class="controls">
      <button v-for="n in [0,63,64,127]" :key="n" type="button" :aria-pressed="n===start" @click="start=n">行 {{n}}</button>
    </div>
    <div class="strip" aria-hidden="true">
      <span v-if="hit" class="history" :style="{flex:hit}"></span>
      <span v-if="pad" class="accent" :style="{flex:pad}"></span>
      <span class="solid" :style="{flex:128-start}"></span>
    </div>
    <div class="track" aria-live="polite"><b class="label">复用 {{hit}}</b><b class="extra">计分前重算 {{pad}}</b><b class="focus">计分 {{128-start}} 行</b></div>
    <div class="box space">另算最后一行做续写。主干输入 {{129-hit}} 行，返回 {{128-start}} 个目标分数。</div>
    <figcaption>假定前八页都存在。色带仅画位置 0–127，位置 128 单列。取行 63 和 64 可对照真实记录，其余起点可按同一公式推演。</figcaption>
  </figure>
</template>
