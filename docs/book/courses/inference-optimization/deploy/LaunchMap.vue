<script setup>
import { ref } from "vue"
import "./plots.css"
const i=ref(0)
const data=[
 [125,'cudaGraphLaunch','1.091','1.158',['嵌入与归一化','BF16 GEMM','Triton 归约','Triton 逐元素']],
 [131,'cudaLaunchKernel','1.239','1.278',['写入 33 个 KV 槽']],
 [1626,'cuLaunchKernel','5.625','18.308',['两行词表投影']]]
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">沿主机发起的工作定位设备活动</div>
    <div class="controls"><button v-for="(s,j) in ['首段重放','首层写页','词表投影']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
    <div class="canvas">主机 {{data[i][2]}} ms · {{data[i][1]}}</div>
    <div class="readout"><b>↓ 关联编号 {{data[i][0]}}</b><span>设备首项 {{data[i][3]}} ms</span></div>
    <div class="stepbar"><span class="yes" v-for="s in data[i][4]" :key="s">{{s}}</span></div>
    <div class="result" aria-live="polite">一次启动对应 {{data[i][4].length}} 个设备内核。{{i===2?'投影提交后仍需等待前面的工作。':''}}</div>
  </div>
  <figcaption>第一轮轨迹的三个局部。两侧时刻相对同一原点，格子只表示活动顺序。</figcaption>
</figure>
</template>
