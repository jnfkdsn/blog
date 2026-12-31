<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["直发 · KV 先","直发 · 专家先","代收 · KV 先","代收 · 专家先"]
const x=computed(()=>pick.value<2?9:5)
const early=computed(()=>pick.value%2===1)
const ea=computed(()=>x.value+(early.value?0:52))
const ready=computed(()=>Math.max(56,52+(early.value?x.value:0)))
const bars=computed(()=>[
 [['KV',early.value?x.value:0,52],['EP',early.value?0:52,x.value]],
 [['KV',0,56]],
 [['确认',ready.value,4],['交付',ready.value+4,8]]
])
</script>

<template>
  <figure class="di cp ep" data-demo="SharedPort">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="tally"><span>0</span><span>至 74 拍</span></div>
    <div v-for="(row,i) of bars" :key="i">
      <div class="note">{{['正向 · 两笔共用','反向 · 迁移','两向都到达之后'][i]}}</div>
      <div class="ruler">
        <i v-for="[name,l,n] of row" :key="name" :style="{left:l/74*100+'%',width:n/74*100+'%'}" :class="{alt:name==='EP'||name==='交付'}">{{name==='KV'?'KV':name==='EP'?'E':''}}</i>
      </div>
    </div>
    <div class="readout" aria-live="polite">专家在 {{ea}} 到达，交付在 {{ready+12}}。<strong>{{ea<=60&&ready+12<=72?'均达标':ea>60?'专家超时':'交付超时'}}</strong>。</div>
    <figcaption>E 为专家输入。最后一排先确认四拍，再用八拍交付。专家和词元各自的期限为 60、72。</figcaption>
  </figure>
</template>
