<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const i=ref(0),bias=ref(false)
const rows=[['n15',29,0],['n16',28.875,0.043322],['long63',29.125,0.036728]]
const r=computed(()=>rows[i.value])
const b=computed(()=>r.value[1]+(bias.value?0.0625:0))
</script>

<template>
<figure class="ve" data-demo="Flip">
<div class="controls"><button v-for="(d,n) in rows" :key="d[0]" :aria-pressed="i===n" @click="i=n;bias=false">{{d[0]}}</button></div>
<div class="controls"><button :aria-pressed="!bias" @click="bias=false">原始分数</button><button :aria-pressed="bias" :disabled="i===2" @click="bias=true" :style="{opacity:i===2?0.35:1}">给 26081 加 0.0625</button></div>
<div aria-live="polite">
<div v-for="(z,n) in [29,b]" :key="n" class="line">
<div class="track"><b>{{n?26081:12095}}</b> {{z}} <span class="label" v-if="(b>29?1:0)===n">贪心选中</span></div>
<div class="strip"><span :class="n?'solid':'history'" :style="{width:((z-28.75)*200)+'%'}"></span></div></div>
<div class="box">两列分差 {{Math.abs(29-b)}}<br/>原始分布相对 n15 的总变差 {{r[2]}}</div></div>
<figcaption>条带截取 28.75 至 29.25。总变差取自由生成首步与 n15 的直接对照，用原始全词表按 FP32 估算。偏置只在前两组实验中使用。</figcaption>
</figure>
</template>
