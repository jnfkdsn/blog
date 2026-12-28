<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const modes=['单输出整图','残差后切开','整图交付两个结果']
const i=ref(0)
const rows=computed(()=>[
 [['输入读取',512],['残差写回',0],['残差读取',0]],
 [['输入读取',256],['残差写回',256],['残差读取',512]],
 [['输入读取',256],['残差写回',256],['残差读取',256]]
][i.value])
const total=computed(()=>rows.value.reduce((v,x)=>v+x[1],0))
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一批残差的读取、重算与写回</div>
    <div class="controls"><button type="button" v-for="(label,j) in modes" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div>
    <div v-for="[label,v] in rows" :key="label" class="meter">
<div class="readout"><span>{{label}}</span><b>{{v}} KiB</b></div><div class="lane"><i :style="{width:v/512*100+'%'}"></i></div></div>
<div class="result" aria-live="polite">{{i===1?2:1}} 个内核　合计 {{total}} KiB<br>{{['第二遍再做一次加法。','第一段写出残差，第二段从中读取两遍。','第一遍归约同时保留残差，第二遍读回。'][i]}}</div>
  </div>
  <figcaption>图中统计 32 行，不含三种方案共有的增益和最终输出。条长按逻辑字节数绘制。</figcaption>
</figure>
</template>
