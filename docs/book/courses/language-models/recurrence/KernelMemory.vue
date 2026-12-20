<script setup>
import {computed, ref} from 'vue'
import './figures.css'
const flip=ref(false), t=ref(3), weight=ref(1)
const vals=computed(()=> flip.value ? [3,1,8] : [1,3,8])
const x=computed(()=>t.value===1 ? vals.value[0]:4)
const n=computed(()=>Math.min(t.value,2))
const m=computed(()=>Number(t.value===3))
const num=computed(()=>weight.value*x.value+8*m.value)
const den=computed(()=>weight.value*n.value+m.value)
</script>
<template>
  <figure class="rec-figure">
    <strong>两类键的写入顺序和加权平均</strong>
    <div class="controls">
      <button :aria-pressed="flip" @click="flip=!flip">交换前两项</button>
      <span>已写 {{t}} 项</span>
    </div>
    <div class="strip" style="grid-template-columns:repeat(3,1fr)">
      <button v-for="(v,i) in vals" :key="i" :aria-label="'读到第'+(i+1)+'项'" :aria-pressed="t===i+1"
              :class="{near:i+1<t}" @click="t=i+1">{{i===2?'乙':'甲'}} · {{v}}</button>
    </div>
    <div class="pair">
      <div class="tile">总和 S<br><strong>({{x}}, {{8*m}})</strong></div>
      <div class="tile">次数 z<br><strong>({{n}}, {{m}})</strong></div>
    </div>
    <label class="range">查询特征　甲 {{weight}}　乙 1
      <input v-model.number="weight" type="range" min="0" max="5" step=".5">
    </label>
    <div aria-live="polite" class="summary">
      <span class="readout" v-if="den">{{num}} ÷ {{den}} ≈ {{(num/den).toFixed(3)}}</span>
      <span v-else>只有甲类记录，查询给它们的权重为 0，分母为零。</span>
    </div>
    <figcaption>点一项可读取截至该项的前缀。固定查询，先在第一项交换顺序，再到第二项比较。最后把甲的权重降到 0。</figcaption>
  </figure>
</template>
