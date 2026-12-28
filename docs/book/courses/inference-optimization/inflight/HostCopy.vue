<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const step=ref(1)
const view=computed(()=>[
 ['CPU 写入','等待上传','等待计算','等待下载'],
 ['DMA 读取','DMA 写入','等待计算','等待下载'],
 ['可重写','矩阵乘法读取','矩阵乘法写入','等待下载'],
 ['可重写','可重写','DMA 读取','DMA 写入'],
 ['可重写','可重写','可重写','CPU 可读']
][step.value])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一批数据在四个地址上的访问权限</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['准备','上传中','计算中','下载中','下载完成']" :key="label" :aria-pressed="step===i" @click="step=i">{{ label }}</button></div>
    <div class="pair" aria-live="polite">
      <div v-for="(label,i) in ['主机输入 h','设备输入 x','设备输出 y','主机结果 r']" :key="label" :class="{lit:view[i].includes('可')}">{{label}}<br><b>{{view[i]}}</b></div>
    </div>
    <div class="result">{{['准备好输入后才能上传。','即使提交已经返回，也不能重写 h。','x 仍有读者，但 h 已可装入下一批。','下一批可以上传，不能覆盖 y。','结果可读，r 要等 CPU 的最后一次访问结束才能回收。'][step]}}</div>
  </div>
  <figcaption>假设已收到前一阶段的完成通知。只显示本批访问，亮色表示允许 CPU 读取结果或允许新批覆盖旧值。</figcaption>
</figure>
</template>
